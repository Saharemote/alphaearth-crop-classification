// AlphaEarth crop classification: corrected GEE export
var year = 2024;
var folder = 'AlphaEarth_Crop_2024';
var county = ee.FeatureCollection('TIGER/2018/Counties')
  .filter(ee.Filter.eq('STATEFP', '16'))
  .filter(ee.Filter.eq('NAME', 'Twin Falls'));
var region = county.geometry();
var proj = ee.Projection('EPSG:5070').atScale(10);
var start = ee.Date.fromYMD(year, 1, 1);
var end = start.advance(1, 'year');
print('County count (expected 1)', county.size());
var aeCol = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
  .filterBounds(region).filterDate(start, end);
print('AlphaEarth image count', aeCol.size());
print('Embedding versions', aeCol.aggregate_histogram('DATASET_VERSION'));
var aeNames = [];
for (var i = 0; i < 64; i++) aeNames.push('A' + ('0' + i).slice(-2));
var ae = aeCol.mosaic().select(aeNames).clip(region).toFloat();
var cdlCol = ee.ImageCollection('USDA/NASS/CDL').filterDate(start, end);
print('CDL image count', cdlCol.size());
var cdl = ee.Image(cdlCol.first()).select('cropland');
print('CDL native projection', cdl.projection());
var label = cdl.remap([1,43,24,36],[1,2,3,4],0).rename('label').toByte().clip(region);
var bands = ['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12'];
var baseNames = bands.concat(['NDVI','NDMI','EVI']);
var raw = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(region).filterDate(start,end);
print('Raw Sentinel-2 annual count', raw.size());
function preprocess(im) {
  var scl = im.select('SCL');
  var clear = scl.eq(4).or(scl.eq(5)).or(scl.eq(6));
  var x = im.select(bands).multiply(0.0001).updateMask(clear);
  var ndvi = x.normalizedDifference(['B8','B4']).rename('NDVI');
  var ndmi = x.normalizedDifference(['B8','B11']).rename('NDMI');
  var evi = x.expression('2.5*(n-r)/(n+6*r-7.5*b+1)', {
    n:x.select('B8'),r:x.select('B4'),b:x.select('B2')}).rename('EVI');
  return x.addBands([ndvi,ndmi,evi]).toFloat().copyProperties(im,['system:time_start']);
}
var windows = [[4,6,'spring'],[6,8,'summer'],[8,11,'fall']];
var s2Names = [];
var seasonal = windows.map(function(w) {
  var c = raw.filterDate(ee.Date.fromYMD(year,w[0],1),ee.Date.fromYMD(year,w[1],1));
  print(w[2] + ' raw image count', c.size());
  // Filter dates on original imagery, then preprocess.
  var processed = c.map(preprocess);
  var names = baseNames.map(function(b){return 'S2_' + w[2] + '_' + b;});
  s2Names = s2Names.concat(names);
  // A fully masked template preserves band schema without inventing observations.
  var empty = ee.Image.constant(ee.List.repeat(0,baseNames.length))
    .rename(baseNames).toFloat().updateMask(ee.Image.constant(0));
  var safe = processed.merge(ee.ImageCollection.fromImages([empty]));
  var count = safe.select('B4').count().unmask(0);
  var composite = safe.median().select(baseNames).updateMask(count.gte(3));
  return composite.rename(names);
});
var features = ee.Image.cat(seasonal).clip(region).toFloat().addBands(ae);
var common = features.mask().reduce(ee.Reducer.min());
features = features.updateMask(common);
var featureNames = s2Names.concat(aeNames);
print('Feature names (expected 103)', features.bandNames());
print('Predictor count', featureNames.length);
var coords = ee.Image.pixelCoordinates(proj).rename(['col','row']).toInt();
var sampleImage = features.addBands(label).addBands(coords).updateMask(label.gt(0));
var samples = sampleImage.stratifiedSample({numPoints:2500,classBand:'label',region:region,projection:proj,scale:10,seed:42,tileScale:8,geometries:false,dropNulls:true});
// Full sampling is expensive. Enable only if you want an interactive count.
var CHECK_SAMPLE_COUNTS = false;
if (CHECK_SAMPLE_COUNTS) print('Sample class counts', samples.aggregate_histogram('label'));
Map.centerObject(county,9);
Map.addLayer(label.selfMask(),{min:1,max:4,palette:['ffd700','ff6347','d2b48c','228b22']},'CDL target crops');
Map.addLayer(ae,{bands:['A01','A16','A09'],min:-0.3,max:0.3},'AlphaEarth',false);
// Default: small mapping area to keep storage manageable.
var EXPORT_FULL_COUNTY = false;
var demo = ee.Geometry.Point([-114.6,42.58]).buffer(5000).bounds().intersection(region,1);
var exportRegion = EXPORT_FULL_COUNTY ? region : demo;
Map.addLayer(exportRegion,{color:'blue'},'Raster Export Area');
Export.table.toDrive({collection:samples,description:'samples_2024',folder:folder,fileNamePrefix:'samples_2024',fileFormat:'CSV',selectors:featureNames.concat(['label','col','row'])});
print('EXPORT TASK 1 CREATED: samples_2024');
Export.image.toDrive({image:features.addBands(label).addBands(coords).toFloat().unmask(-9999,false),description:'map_stack_2024',folder:folder,fileNamePrefix:'map_stack_2024',region:exportRegion,crs:'EPSG:5070',scale:10,maxPixels:1e13,fileFormat:'GeoTIFF',formatOptions:{cloudOptimized:true,noData:-9999}});

print('EXPORT TASK 2 CREATED: map_stack_2024');
print('OPEN TASKS TAB AND RUN BOTH EXPORTS');
