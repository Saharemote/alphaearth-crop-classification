# AlphaEarth vs Sentinel-2: Spatial Crop Classification Benchmark

A reproducible downstream classification experiment in Twin Falls County, Idaho (2024). **Status: 2024 benchmark completed; study-area figure generation pending on local exports.**

## Question
Does adding annual satellite embeddings improve agreement with USDA CDL in spatially held-out blocks compared with seasonal Sentinel-2 features?

## Corrected export edition
The GEE script filters original imagery before preprocessing, retains time metadata, preserves the seasonal band schema, and creates both export tasks explicitly with client-side CSV selectors. If you already submitted the corrected GEE exports, do not submit duplicate tasks.

## Run in order
1. Open https://code.earthengine.google.com/, paste `gee/01_export.js`, click Run. In Tasks, start both exports. Wait until both succeed. Outputs go to Google Drive `AlphaEarth_Crop_2024`.
2. Upload `AlphaEarth_Crop_Classification_2024_GitHub.zip` to the root of Google Drive (MyDrive). Then upload `notebooks/run_project.ipynb` to https://colab.research.google.com/. Run its cells in order. The notebook mounts Drive, installs dependencies and executes the scripts. Follow the notebook's repository setup instructions first.
3. Inspect `results/metrics.csv`, `class_metrics.csv`, `split_counts.csv`, `cv_folds.csv`, confusion matrices and maps. Do not tune using the test results.
4. Publish small figures and CSV metrics with this README. Keep large input rasters and model binaries out of GitHub. The included summary tables and statistical figures are from the completed notebook run. The Colab workflow generates the study-area and raster figures from your local exports.

## Method
- EPSG:5070, 10 m grid. Three seasonal median composites (Apr–May, Jun–Jul, Aug–Oct); SCL mask and at least three clear red-band observations per season. Ten spectral bands + NDVI, NDMI and EVI per season. 20 m Sentinel-2 bands are sampled at 10 m; this does not create new spatial detail.
- 64 annual embedding features. Up to 2,500 CDL samples per class, common valid feature mask. Labels 1 corn, 2 potato, 3 winter wheat, 4 alfalfa. Inspect CDL native projection in Earth Engine; native 2024 product is 10 m, catalog metadata may differ.
- Shared spatial split: first fold of seeded five-fold StratifiedGroupKFold held out; 5 km groups, 500 m buffer from held-out block boundaries. Three grouped CV folds on remaining development data with the same buffer rule. Tune depth using mean macro F1; refit on development data; evaluate fixed test blocks once. Actual proportions vary. A missing class fails fast rather than silently accepting an invalid split.
- RF and XGBoost each with S2, embeddings and combined features. Accuracy, balanced accuracy, macro F1, kappa, macro IoU, class metrics, confusion matrices, impurity/gain-based feature importance (not causal), paired block bootstrap intervals (conditional on fixed test blocks; unreliable with very few blocks).
- Raster mapping: ~10 km demo near Filer. Predictions restricted to four CDL target crop types; this is not autonomous wall-to-wall crop discovery. Error map restricted to held-out blocks. Probability not calibrated. If demo contains no held-out blocks, the error panel is empty by design. Metrics are from held-out sample points, not map pixels. Full county raster export is intentionally omitted to manage storage.

## Scientific limitations
CDL is a classified reference product, not independent field truth. Google documents CDL as a training target in the released AlphaEarth model v2.1; overlap with evaluation locations/years is not ruled out. Spatial holdout prevents downstream block overlap, not foundation-model pretraining leakage. CDL uses optical imagery too. Annual embeddings have a wider temporal/sensor scope than the seasonal S2 baseline. Equal class sampling does not estimate area-weighted regional accuracy. Block buffers mitigate but cannot guarantee field-level independence without field IDs. Only one region and year are studied. Independent field labels and unseen years/regions are needed for broader claims.

## Results — 2024 spatial holdout

10,000 samples; 6,862 development, 2,404 test and 734 buffer-excluded samples. Test agreement with CDL:

| Model | Accuracy (%) | Macro F1 |
|---|---:|---:|
| RF Sentinel-2 | 96.21 | 0.9610 |
| RF AlphaEarth | 97.46 | 0.9739 |
| RF Combined | 97.42 | 0.9735 |
| XGB Sentinel-2 | 96.63 | 0.9654 |
| XGB AlphaEarth | 97.46 | 0.9739 |
| XGB Combined | 97.63 | 0.9757 |

AlphaEarth-only models improved macro F1 over the corresponding Sentinel-2 baselines. The paired bootstrap intervals for the four embedding-based comparisons were above zero; this does not establish a significant combined-versus-embedding-only difference. See `results/` for exported summary tables.

![Spatial holdout macro F1](figures/01_macro_f1_intervals.png)

## Study area and publication figures

The integrated notebook calls `src/study_area.py` and `src/improve_plots.py` after model mapping. Existing model results can be reused (set `RETRAIN=True` for a fresh run). The study-area script validates the observed coordinate convention X = 10 × col − 5, Y = 10 × row + 5 against up to 5,000 raster pixels and checks sample locations against the buffered Census county boundary. It creates a four-panel locator, crop sample and CDL reference figure plus a separate CDL map (600 DPI PNG and PDF), and local GeoPackages. The county outline is a simplified 2018 Census visualization boundary, not a replacement for the GEE sampling boundary. Grid north and projected scale bars are used.

After running, copy `00_Study_Area.png` and other desired publication figures from the Drive results folder into `figures/`. The study-area figure itself is not bundled because the original exported sample CSV and GeoTIFF are not available here. Statistical figures are already included. The raster maps are CDL-conditioned, not independent crop discovery.

## References and attribution
- Brown et al. (2025), AlphaEarth Foundations: https://doi.org/10.48550/arXiv.2507.22291
- Google/Google DeepMind Satellite Embedding V1 (CC BY 4.0): https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL
- USDA NASS CDL (public domain): https://developers.google.com/earth-engine/datasets/catalog/USDA_NASS_CDL
- Copernicus Sentinel-2 surface reflectance: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- Grouped stratification: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html

Code licensing is separate from dataset licensing. Attribute data providers in any shared outputs.

- Census cartographic boundaries: https://www.census.gov/geographies/mapping-files/2018/geo/carto-boundary-file.html
