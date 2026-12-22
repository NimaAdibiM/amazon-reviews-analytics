import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evaluation"))
from benchmark import CATS, intervals, keyed_delta, scores
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"training"))
from models import FITTER, proposals


class Pipeline(unittest.TestCase):
    def test_paired_direction(self):
        y=np.array([.3,.7])
        d=keyed_delta(y,np.array([.1,.4]),np.array([.2,.3]))
        np.testing.assert_allclose(d,[.1,-.1])
        self.assertAlmostEqual(scores(y,y)["r2"],1)

    def test_shared_parent_bootstrap(self):
        idx=pd.MultiIndex.from_product([CATS,["a","b","c","d"]],names=["category","parent_asin"])
        d=np.tile(np.repeat([[.01],[.02],[.03],[.04]],4,axis=1),(4,1))
        rows,contrasts=intervals(d,idx,100)
        self.assertAlmostEqual(rows[0]["gain_mae"],.025)
        for row in contrasts:
            self.assertAlmostEqual(row["simultaneous_upper95"],0)
            self.assertAlmostEqual(row["simultaneous_lower95"],0)

    def test_checkpoint_matches_measurement(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(500,4)).astype("float32")
        y=(x[:,0]>0).astype("float32")*.4
        for family,fit in FITTER.items():
            model,t=fit(x[:400],y[:400],x[400:],y[400:],proposals(family)[0],42,5)
            score=np.abs(y[400:]-np.clip(model.predict(x[400:]),0,1)).mean()
            self.assertAlmostEqual(t.best,score,places=6)


if __name__=="__main__":
    unittest.main()
