import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train import buffered, metrics
class ValidationTests(unittest.TestCase):
    def test_buffer(self):
        xy=np.array([[499,100],[450,100],[400,100],[550,100]])
        np.testing.assert_array_equal(buffered(np.array([0,1,2]),np.array([3]),xy,500,50),[1,2])
    def test_perfect_prediction(self):
        y=np.arange(4)
        for value in metrics(y,y).values(): self.assertAlmostEqual(value,1)
if __name__=='__main__': unittest.main()
