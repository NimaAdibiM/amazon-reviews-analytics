"""Small synthetic smoke test. Only the real input fingerprint check is substituted.
Each candidate is capped at one epoch or tree. No project outputs are written.
"""
import contextlib
import io
from pathlib import Path
import tempfile
import shutil
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evaluation"))
import benchmark
import verify
import report
from benchmark import frozen, np, pd
import run

class MiniRun(unittest.TestCase):
    def test_freeze_prediction_scoring_and_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=root/"source"
            split=root/"data_split"
            step=root/"preprocessing"
            out=root/"results/training"
            for p in (data,split,out,root/"training"):
                p.mkdir(parents=True)
            for name in ("run.py","models.py","frozen.py"):
                shutil.copy2(run.ROOT/"training"/name,root/"training"/name)
            rng=np.random.default_rng(42)
            assignments=[]
            labels=[]
            features=[]
            schemas={}
            for c in frozen.CATS:
                parts={}
                for j,stage in enumerate(("train","validation","test")):
                    folder=step/"cache"/c/stage
                    folder.mkdir(parents=True)
                    ids=[f"{c}-{stage}-{i}" for i in range(50)]
                    x=rng.normal(size=(len(ids),6)).astype("float32")
                    for block in ("hgb","linear"):
                        np.save(folder/(block+".npy"),x)
                    pd.DataFrame(dict(parent_asin=ids,early_low_star_share=.2)).to_csv(folder/"keys.csv.gz",index=False)
                    for i,key in enumerate(ids):
                        assignments.append([c,key,j*10+1,j*10+3,stage])
                        labels.append([c,key,i%6,(i%6)/10])
                        features.append([c,key,.2,25,0,8])
                arms={a:list(range(n)) for a,n in zip(("S","T","ST","B2","B2+T"),(3,3,6,2,5))}
                file=step/"evidence"/c/"schema.json"
                frozen.write(file,dict(arm_indices=dict(linear=arms,hgb=arms)))
                schemas[c]=frozen.sha(file)
            frozen.write(step/"evidence/complete.json",dict(schemas=schemas))
            frozen.write(split/"manifest.json",dict(bounds_ms=[10,20]))
            pd.DataFrame(assignments,columns=["category","parent_asin","t5_utc_ms","t15_utc_ms","split"]).to_csv(split/"assignments.csv.gz",index=False)
            pd.DataFrame(columns=["category","parent_asin","split"]).to_csv(split/"historical_exposure.csv",index=False)
            pd.DataFrame(labels,columns=["category","parent_asin","future_low_count","future_low_share"]).to_csv(data/"labels.csv.gz",index=False)
            pd.DataFrame(features,columns=["category","parent_asin","early_low_star_share","body_words_mean","body_missing_count","early_window_days"]).to_csv(data/"features.csv.gz",index=False)
            frozen.write(data/"manifest.json",{"labels.csv.gz":dict(sha256=frozen.sha(data/"labels.csv.gz"))})
            results=root/"results/evaluation"
            with patch.multiple(run,ROOT=root,OUT=out,PREP=step,CAP=dict(linear=1,mlp=1,hgb=1)), \
                 patch.object(frozen,"verify_inputs",return_value=(schemas,True)), \
                 patch.multiple(report,ROOT=root,OUT=results), contextlib.redirect_stdout(io.StringIO()):
                run.identity(data)
                for task in run.tasks():
                    run.problem(task,data)
                run.freeze()
                run.predict("validation",data)
                run.predict("test",data)
                benchmark.evaluate(root,data,results)
                verify.run(root,data,True)
                report.main()
                self.assertEqual(len(pd.read_csv(results/"selected_models.csv")),44)
                self.assertEqual(len(pd.read_csv(results/"benchmark.csv")),156)
                self.assertTrue((results/"BENCHMARK_FA.md").is_file())
                preds=out/"test_predictions.csv.gz"
                tampered=pd.read_csv(preds)
                tampered.loc[0,"raw_prediction"]+=.01
                tampered.to_csv(preds,index=False)
                with self.assertRaisesRegex(ValueError,"Prediction replay mismatch"):
                    benchmark.evaluate(root,data,root/"invalid")
                self.assertFalse((root/"invalid").exists())
                chosen=out/"checkpoints/All_Beauty/mlp/T/selected.json"
                (chosen.parent/frozen.read(chosen)["model"]).write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError,"joblib"):
                    frozen.check(root,data)

if __name__=="__main__":
    unittest.main()
