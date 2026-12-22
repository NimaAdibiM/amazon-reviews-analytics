"""Train by category, select by validation, freeze, then predict the common Test."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
import time
import platform
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
import joblib
import frozen
import numpy as np
import pandas as pd
from models import ARMS, CAP, FITTER, SEED, TRIALS, proposals

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/training"
PREP = ROOT / "preprocessing"
CATS = ["All_Beauty","Appliances","Beauty_and_Personal_Care","Electronics"]


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def loadpart(cat,stage,arm,fam):
    folder = PREP/"cache"/cat/stage
    keys = pd.read_csv(folder/"keys.csv.gz",dtype={"parent_asin":str})
    if fam=="baseline":
        return keys,None
    spec=json.loads((PREP/"evidence"/cat/"schema.json").read_text())
    block="hgb" if fam=="hgb" else "linear"
    cols=spec["arm_indices"][block][arm]
    mat=np.load(folder/(block+".npy"),mmap_mode="r")
    return keys,np.ascontiguousarray(mat[:,cols])


def targets(source,cat):
    needed = ["parent_asin","category","future_low_share"]
    ids = {s:loadpart(cat,s,"B1","baseline")[0].parent_asin for s in ("train","validation")}
    allowed = set(ids["train"]) | set(ids["validation"])
    pieces=[]
    for part in pd.read_csv(source/"labels.csv.gz",usecols=needed,dtype={"parent_asin":str},chunksize=100000):
        pieces.append(part.loc[(part.category==cat)&part.parent_asin.isin(allowed)])
    y=pd.concat(pieces).set_index("parent_asin").future_low_share
    frozen.require(y.index.is_unique and len(y)==len(allowed) and y.between(0,1).all(),cat)
    return [y.loc[ids[s]].to_numpy(dtype=np.float32) for s in ("train","validation")]


def problem(task,source):
    cat,fam,arm=task
    folder=OUT/"checkpoints"/cat/fam/arm
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"selected.json").exists():
        return
    yt,yv=targets(source,cat)
    xt=loadpart(cat,"train",arm,fam)[1]
    xv=loadpart(cat,"validation",arm,fam)[1]
    if fam=="baseline":
        write(folder/"selected.json",dict(train_median=float(np.round(np.median(yt),6)),arm=arm))
        return
    records=[]
    for i,p in enumerate(proposals(fam)):
        receipt=folder/f"trial_{i}.json"
        if receipt.exists():
            records.append(json.loads(receipt.read_text()))
            continue
        start=time.monotonic()
        model,h=FITTER[fam](xt,yt,xv,yv,p,SEED,CAP[fam])
        score=h.best
        rec=dict(trial=i,params=p,seed=SEED,validation_mae=score,best_stage=h.best_epoch,history=h.history,
                 seconds=time.monotonic()-start)
        if all(score<r["validation_mae"] for r in records):
            path=folder/f"candidate_{i}.joblib"
            joblib.dump(model,path.with_suffix(".tmp"),compress=1)
            path.with_suffix(".tmp").replace(path)
        write(receipt,rec)
        records.append(rec)
        print(cat,fam,arm,i+1,"/8",round(rec["seconds"],1),flush=True)
    winner=min(records,key=lambda r:r["validation_mae"])
    path=folder/f"candidate_{winner['trial']}.joblib"
    write(folder/"selected.json",dict(trial=winner["trial"],model=path.name,sha256=digest(path),
                                      validation_mae=winner["validation_mae"],best_stage=winner["best_stage"]))


def identity(source):
    """Refuse to resume across changes to inputs, search, fit code or software versions."""
    import sklearn
    state=dict(python=platform.python_version(),platform=platform.platform(),pandas=pd.__version__,joblib=joblib.__version__,
               preparation=digest(PREP/"evidence/complete.json"),
               schemas={c:digest(PREP/"evidence"/c/"schema.json") for c in CATS},
               labels=digest(source/"labels.csv.gz"),training_code=digest(Path(__file__).with_name("models.py")),
               runner_code=digest(Path(__file__)),gate_code=digest(Path(__file__).with_name('frozen.py')),sklearn=sklearn.__version__,numpy=np.__version__,seed=SEED,trials=TRIALS)
    label_expected=json.loads((source/"manifest.json").read_text())["labels.csv.gz"]["sha256"]
    if state["labels"]!=label_expected: raise ValueError("Phase 2 label checksum mismatch")
    receipt=OUT/"training_identity.json"
    if receipt.exists():
        if json.loads(receipt.read_text())!=state: raise ValueError("Inputs or training setup changed; use a fresh results directory")
    else:
        write(receipt,state)


def tasks():
    return [(c,f,a) for c in CATS for f,arms in ARMS.items() for a in arms]


def freeze():
    artifacts,trial_files=frozen.inventory(ROOT)
    data=dict(version=2,identity=digest(OUT/"training_identity.json"),models=artifacts,trial_files=trial_files,
        preparation=digest(PREP/"evidence/complete.json"),
        schemas={c:digest(PREP/"evidence"/c/"schema.json") for c in CATS},seed=SEED,trials=TRIALS)
    path=OUT/"freeze.json"
    lock=ROOT/"results/training/freeze_lock.json"
    if lock.exists():
        frozen.require(path.is_file() and frozen.read(path)==data and
                       frozen.read(lock)=={"sha256":digest(path)},"Cannot replace a locked run")
        return
    if path.exists():
        frozen.require(frozen.read(path)==data,"Inconsistent existing freeze")
    write(path,data)
    write(lock,dict(sha256=digest(path)))


def predict(stage,source):
    if stage=="test":
        # Reproduce validation with the locked winners before touching the Test predictions.
        _,receipt=frozen.replay(ROOT,source,("validation",))
        write(OUT/"validation_replay.json",receipt)
    fr,h=frozen.check(ROOT,source)
    frame=frozen.generate(ROOT,stage,fr)
    if stage=="validation":
        frozen.validate_selection(ROOT,source,frame)
    path=OUT/f"{stage}_predictions.csv.gz"
    if path.exists():
        frozen.compare(pd.read_csv(path,dtype={k:str for k in frozen.KEY},keep_default_na=False,
                            float_precision="round_trip"),frame)
    else:
        tmp=path.with_suffix(".tmp")
        frame.to_csv(tmp,index=False,compression={"method":"gzip","mtime":0})
        tmp.replace(path)
    print("PASS",stage,len(frame),"freeze",h,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=["train","predict-test"])
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=3)
    args=cli.parse_args()
    if (OUT/"freeze.json").exists() and digest(OUT/"freeze.json")==frozen.LEGACY:
        frozen.replay(ROOT,args.source)
        print("Original run already frozen. Replayed without training or replacing results.")
        raise SystemExit(0)
    if args.stage=="train":
        OUT.mkdir(parents=True,exist_ok=True)
        if args.workers<1: raise ValueError("workers must be positive")
        _,is_e5=frozen.verify_inputs(ROOT,args.source)
        frozen.require(is_e5,"E5 inputs required")
        if (ROOT/"results/training/freeze_lock.json").exists():
            frozen.check(ROOT,args.source)
            predict("validation",args.source)
            raise SystemExit(0)
        identity(args.source)
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(problem,tasks(),repeat(args.source)))
        freeze()
        predict("validation",args.source)
    else:
        predict("test",args.source)
