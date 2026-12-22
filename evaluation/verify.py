"""Verify the frozen run independently of the supplied predictions, even with python -O."""
import argparse
from pathlib import Path
from benchmark import frozen,read_keys,sha
import numpy as np

def run(root,source,full):
    out=root/"results/evaluation"
    if full:
        _,receipt=frozen.replay(root,source)
        evaluation=frozen.read(out/"evaluation_receipt.json")
        frozen.require(evaluation["sha256"]["freeze.json"]==receipt["freeze_sha256"],"Stale freeze")
        frozen.require(evaluation["sha256"]["test_predictions.csv.gz"]==receipt["stages"]["test"]["sha256"],"Stale predictions")
        if receipt["freeze_sha256"]!=frozen.LEGACY:
            frozen.require(evaluation["replay"]==receipt==frozen.read(out/"replay_receipt.json"),"Replay differs")
        names={"benchmark","mae_intervals","paired_gains","category_contrasts","error_groups","error_examples","sensitivity_excluding_exposed"}
        frozen.require(set(evaluation["outputs"])==names,"Missing output table")
        for table,h in evaluation["outputs"].items():
            frozen.require(sha(out/(table+".csv"))==h,table)
    else:
        frozen.verify_inputs(root,source)
    step=root/"data_split"
    m=frozen.read(step/"manifest.json")
    assignments=read_keys(step/"assignments.csv.gz")
    b1,b2=m["bounds_ms"]
    parents=assignments.groupby(level=1)
    frozen.require(parents.split.nunique().max()==1,"Parent split leakage")
    clocks=parents.agg({"t5_utc_ms":"min","t15_utc_ms":"max","split":"first"})
    expected=np.select([clocks.t15_utc_ms<b1,(clocks.t5_utc_ms>=b1)&(clocks.t15_utc_ms<b2),clocks.t5_utc_ms>=b2],
                       ["train","validation","test"],default="excluded")
    frozen.require(np.array_equal(expected,clocks.split),"Time split mismatch")
    if full:
        frozen.write(out/"verification.json",dict(status="passed",replay=receipt,temporal_split=True,
                     evaluation_sha256=sha(out/"evaluation_receipt.json")))
    print("PASS temporal split, parent isolation and input hashes"+(", frozen replay and benchmark tables" if full else ""))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--full",action="store_true")
    args=cli.parse_args()
    run(Path(__file__).resolve().parents[1],args.source,args.full)
