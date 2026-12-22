"""Regression cases for empty, incomplete and inconsistent evaluation inputs."""
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evaluation"))
from benchmark import evaluate, frozen
import pandas as pd

class FreezeTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.out=self.root/"results/training"
        self.out.mkdir(parents=True)
        self.fake=pd.DataFrame([["All_Beauty","fake","linear","ST","test",0.15,0.15]],
                               columns=frozen.KEY+frozen.VAL)
        self.fake.to_csv(self.out/"test_predictions.csv.gz",index=False)

    def rejected(self):
        with patch.object(frozen.joblib,"load",side_effect=AssertionError("premature model load")):
            with self.assertRaises((ValueError,FileNotFoundError)):
                evaluate(self.root,self.root,self.root/"results/evaluation")
        self.assertFalse((self.root/"results/evaluation").exists())

    def test_missing_freeze(self):
        self.rejected()

    def test_empty_file_empty_object_and_empty_inventory(self):
        for text in ("","{}",'{"models":{}}','{"models":[]}',"null"):
            with self.subTest(text=text):
                (self.out/"freeze.json").write_text(text)
                self.rejected()

    def test_partial_or_fabricated_inventory(self):
        for count in (1,95,96,97):
            with self.subTest(count=count):
                frozen.write(self.out/"freeze.json",dict(models={str(i):"0"*64 for i in range(count)}))
                self.rejected()

    def test_both_raw_and_clipped_are_checked(self):
        for field in frozen.VAL+frozen.KEY:
            wrong=self.fake.copy()
            wrong.at[0,field]=0.17 if field in frozen.VAL else "other"
            with self.assertRaises(ValueError):
                frozen.compare(wrong,self.fake)

    def test_missing_and_duplicate_rows(self):
        for wrong in (self.fake.iloc[:0],pd.concat([self.fake,self.fake])):
            with self.assertRaises(ValueError):
                frozen.compare(wrong,self.fake)

    def test_no_model_passes_with_altered_bytes(self):
        folder=self.out/"checkpoints/All_Beauty/linear/B2"
        folder.mkdir(parents=True)
        for arm in ("B0","B1"):
            frozen.write(self.out/"checkpoints/All_Beauty/baseline"/arm/"selected.json",dict(arm=arm,train_median=.1))
        for i,p in enumerate(frozen.proposals("linear")):
            frozen.write(folder/f"trial_{i}.json",dict(trial=i,params=p,seed=42,best_stage=1,
                    validation_mae=.1,history=[dict(validation_clipped_mae=.1)]))
        frozen.write(folder/"selected.json",dict(trial=0,model="candidate_0.joblib",best_stage=1,validation_mae=.1,sha256="0"*64))
        with self.assertRaises(FileNotFoundError):
            frozen.inventory(self.root)
        (folder/"candidate_0.joblib").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"candidate_0"):
            frozen.inventory(self.root)

    def test_valid_freeze_but_modified_predictions_stop_evaluation(self):
        # Isolate evaluation from heavy real models, keeping the real replay comparison.
        frozen.write(self.out/"freeze.json",dict(version=2))
        pred=self.fake.copy()
        pred["split"]="validation"
        pred.to_csv(self.out/"validation_predictions.csv.gz",index=False)
        mismatch=self.fake.copy()
        mismatch["raw_prediction"]=mismatch["clipped_prediction"]=0.55
        with patch.object(frozen,"check",return_value=({},'stub')), patch.object(frozen,"validate_selection"), \
             patch.object(frozen,"generate",side_effect=[pred,mismatch]):
            with self.assertRaisesRegex(ValueError,"Prediction replay mismatch"):
                evaluate(self.root,self.root,self.root/"results/evaluation")
        self.assertFalse((self.root/"results/evaluation").exists())

if __name__=="__main__":
    unittest.main()
