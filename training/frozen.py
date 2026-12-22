"""Integrity checks and prediction-only replay of locally trusted checkpoints."""
import hashlib
import json
import platform
import sys
import io
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit.layout_integrity import verify_source
from models import ARMS, SEED, TRIALS, proposals, DenseNet, ValidationHGB, SGDRegressor

CATS = ("All_Beauty","Appliances","Beauty_and_Personal_Care","Electronics")
TASKS = [(c,f,a) for c in CATS for f in ARMS for a in ARMS[f]]
KEY = ["category","parent_asin","family","arm","split"]
VAL = ["raw_prediction","clipped_prediction"]
LEGACY = "a895e64e051cfa680793eed5be06848ed95b2a8d631f584f319678f6c028f049"
OLD_ID = "8b9a41980548179e858b2195779770494f42a5877d280c6489acabfdf2068e22"
SPLIT = "38524d8f0cbe9f88f4dc709758fb415e953be13a56c4d0f6462f0c498566c9e9"
ZIP = "4d95b58a367e1568c74d70c756e74dc4bb8e8b6e34726498b619e31f5411e40c"

def require(ok, message):
    if not ok:
        raise ValueError(str(message))

def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def unique(items):
    result = dict(items)
    require(len(items)==len(result),"Duplicate JSON keys")
    return result

def read(path):
    return json.loads(path.read_text(encoding="utf-8"),object_pairs_hook=unique)

def write(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def verify_inputs(root,source):
    step=root/"preprocessing"
    meta=read(step/"evidence/complete.json")
    src=meta["sources"]
    require(src["assignments"]==sha(root/"data_split/assignments.csv.gz")==SPLIT,"Split mismatch")
    require(sha(root/"data_split/manifest.json")=="88e2d02c401a3832e96c973c9eb029f94d2b17e142fd0dfead56baa08d24882e","Split manifest")
    require(sha(root/"data_split/historical_exposure.csv")=="a865bfb66d3ae0b87254da4eb8f1e435e83c7a38c02fdb3fc8147554b924bd2e","Exposure mismatch")
    for name in ["features.csv.gz","feature_contract.json"]:
        require(sha(source/name)==src[name],name)
    require(sha(source/"labels.csv.gz")=="382d6d8299b640055090c9b9ba08a9a33dfad3bd45d0170e147e05f2d3bab5a1","Labels changed")
    e5="e5_zip" in src
    if e5:
        require(src["e5_zip"]==ZIP,"Wrong E5 input")
        verify_source(root,"preprocessing/prepare_inputs.py",src["prepare_code"])
    routes=pd.read_csv(root/"data_split/assignments.csv.gz",dtype=str,keep_default_na=False)
    schemas={}
    for c in CATS:
        path=step/"evidence"/c/"schema.json"
        s=read(path)
        schemas[c]=sha(path)
        require(s["category"]==c and s["sources"]==src and s["fit_split"]=="train",path)
        if e5:
            require(meta["schemas"][c]==schemas[c] and s["e5"]["dimension"]==384,path)
            for block in ("linear","hgb"):
                for arm,cols in s["arm_indices"][block].items():
                    names=[s["output_names"][block][i] for i in cols]
                    require(sum(n.startswith("e5_") for n in names)==(384 if "T" in arm else 0),arm)
        cat=routes[routes.category==c]
        if not e5:
            lex=s["lexical"]
            fit_path=path.parent/"text_fit_keys.csv.gz"
            require(sha(fit_path)==lex["fit_keys_sha256"] and
                    sha(step/"cache"/c/"tfidf_svd.joblib")==lex["fitted_model_sha256"],"Lexical artifact changed")
            fit=pd.read_csv(fit_path,dtype=str).parent_asin
            train_ids=cat.loc[cat.split=="train","parent_asin"]
            require(fit.is_unique and fit.isin(train_ids).all() and len(fit)==min(len(train_ids),8192),fit_path)
        for stage in ("train","validation","test"):
            folder=step/"cache"/c/stage
            part=s["parts"][stage]
            require(set(part["sha256"])=={"linear.npy","hgb.npy","keys.csv.gz"},folder)
            for name,h in part["sha256"].items():
                require(sha(folder/name)==h,folder/name)
            ids=pd.read_csv(folder/"keys.csv.gz",dtype=str,keep_default_na=False).parent_asin
            expect=cat.loc[cat.split==stage,"parent_asin"].sort_values()
            require(np.array_equal(ids,expect) and ids.is_unique and len(ids)==part["shape"][0],folder)
            if stage=="train":
                require(s["numeric_train_rows"]==len(ids),c)
    return schemas,e5

def inventory(root):
    out=root/"results/training"
    artifacts={}
    trials={}
    for c,f,a in TASKS:
        folder=out/"checkpoints"/c/f/a
        rec=folder/"selected.json"
        r=read(rec)
        artifacts[str(rec.relative_to(out))]=sha(rec)
        if f=="baseline":
            require(r["arm"]==a and 0<=r["train_median"]<=1,rec)
            continue
        scores=[]
        for i,p in enumerate(proposals(f)):
            t=folder/f"trial_{i}.json"
            tr=read(t)
            trials[str(t.relative_to(out))]=sha(t)
            require(tr["trial"]==i and tr["seed"]==SEED and tr["params"]==p,t)
            vals=[x["validation_clipped_mae"] for x in tr["history"]]
            require(vals and all(0<=v<=1 for v in vals) and min(vals)==tr["validation_mae"]
                    and vals.index(min(vals))+1==tr["best_stage"],t)
            scores.append(tr)
        best=min(scores,key=lambda x:x["validation_mae"])
        require(all(r[k]==best[k] for k in ("trial","best_stage","validation_mae")),rec)
        name="candidate_%d.joblib"%best["trial"]
        require(r["model"]==name and sha(folder/name)==r["sha256"],folder/name)
        artifacts[str((folder/name).relative_to(out))]=r["sha256"]
    require(len(artifacts)==96 and len(trials)==352,"Incomplete checkpoint inventory")
    return artifacts,trials

def check(root,source):
    out=root/"results/training"
    file=out/"freeze.json"
    require(file.is_file(),"Missing freeze.json")
    fr=read(file)
    require(isinstance(fr,dict) and isinstance(fr.get("models"),dict) and len(fr["models"])==96,
            "Freeze requires 52 selections and 44 trained models")
    fingerprint=sha(file)
    old=fingerprint==LEGACY
    identity=out/"training_identity.json"
    if old:
        require(sha(identity)==OLD_ID,"Legacy training identity changed")
    else:
        require(fr.get("version")==2 and fr.get("identity")==sha(identity),"Unrecognized freeze")
        require(read(root/"results/training/freeze_lock.json")=={"sha256":fingerprint},"Freeze lock changed")
    state=read(identity)
    require(state["numpy"]==np.__version__ and state["sklearn"]==sklearn.__version__,
            "Run with the original benchmark Python environment")
    require(sha(root/"training/models.py")==state["training_code"] and sha(Path(__file__).with_name("models.py"))==state["training_code"],"Model code changed")
    if not old:
        require(state["python"]==platform.python_version() and state["platform"]==platform.platform()
                and state["pandas"]==pd.__version__ and state["joblib"]==joblib.__version__, "Training environment changed")
        verify_source(root,"training/run.py",state["runner_code"])
        verify_source(root,"training/frozen.py",state["gate_code"])
        require(sha(Path(__file__))==sha(root/"training/frozen.py"),"Loaded gate code differs")
    require(fr["seed"]==state["seed"]==SEED and fr["trials"]==state["trials"]==TRIALS,"Budget mismatch")
    require(fr["preparation"]==state["preparation"]==sha(root/"preprocessing/evidence/complete.json"),"Preparation changed")
    schemas,e5=verify_inputs(root,source)
    require((not old or not e5) and fr["schemas"]==state["schemas"]==schemas and state["labels"]==sha(source/"labels.csv.gz"),"Incompatible run")
    models,trials=inventory(root)
    require(models==fr["models"] and (old or fr["trial_files"]==trials),"Frozen inventory mismatch")
    return fr, fingerprint

def generate(root,stage,fr):
    require(stage in ("validation","test"),"Unknown prediction split")
    out=root/"results/training"
    frames=[]
    for c,f,a in TASKS:
        folder=out/"checkpoints"/c/f/a
        inputs=root/"preprocessing/cache"/c/stage
        keys=pd.read_csv(inputs/"keys.csv.gz",dtype={"parent_asin":str},keep_default_na=False)
        r=read(folder/"selected.json")
        if f=="baseline":
            raw=np.full(len(keys),r["train_median"]) if a=="B0" else keys.early_low_star_share.to_numpy()
        else:
            block="hgb" if f=="hgb" else "linear"
            cols=read(root/"preprocessing/evidence"/c/"schema.json")["arm_indices"][block][a]
            x=np.ascontiguousarray(np.load(inputs/(block+".npy"),mmap_mode="r",allow_pickle=False)[:,cols])
            model=folder/r["model"]
            payload=model.read_bytes()
            require(hashlib.sha256(payload).hexdigest()==fr["models"][str(model.relative_to(out))],model)
            obj=joblib.load(io.BytesIO(payload))
            require(type(obj) is {"linear":SGDRegressor,"hgb":ValidationHGB,"mlp":DenseNet}[f],model)
            with threadpool_limits(limits=1):
                raw=obj.predict(x)
            del x,obj,payload
        raw=np.asarray(raw,dtype=float)
        require(raw.shape==(len(keys),) and np.isfinite(raw).all(),folder)
        frames.append(pd.DataFrame(dict(category=c,parent_asin=keys.parent_asin,family=f,arm=a,
                split=stage,raw_prediction=raw,clipped_prediction=raw.clip(0,1))))
    return pd.concat(frames,ignore_index=True).sort_values(KEY,ignore_index=True)

def compare(saved,expected):
    require(set(saved.columns)==set(KEY+VAL) and len(saved)==len(expected),"Prediction schema or count")
    saved=saved.sort_values(KEY,ignore_index=True)
    require(not saved.duplicated(KEY).any() and np.array_equal(saved[KEY].to_numpy(),expected[KEY].to_numpy()),"Prediction keys differ")
    diff=np.abs(saved[VAL].to_numpy(dtype=float)-expected[VAL].to_numpy(dtype=float))
    require(np.isfinite(diff).all() and (diff==0).all(),f"Prediction replay mismatch, max delta {diff.max()}")
    return float(diff.max())

def validate_selection(root,source,frame):
    truth=pd.read_csv(source/"labels.csv.gz",usecols=KEY[:2]+["future_low_share"],dtype={"parent_asin":str}).set_index(KEY[:2]).future_low_share
    for (c,f,a),rows in frame.groupby(["category","family","arm"]):
        r=read(root/"results/training/checkpoints"/c/f/a/"selected.json")
        if f=="baseline":
            ids=pd.read_csv(root/"preprocessing/cache"/c/"train/keys.csv.gz",dtype=str).parent_asin
            median=float(np.round(np.median(truth.loc[c].loc[ids].to_numpy(dtype=np.float32)),6))
            require(median==r["train_median"],f"{c} baseline mismatch")
        else:
            mae=np.abs(truth.loc[c].loc[rows.parent_asin].to_numpy()-rows.clipped_prediction.to_numpy()).mean()
            require(abs(mae-r["validation_mae"])<1e-7,f"{c}/{f}/{a} validation MAE mismatch")

def replay(root,source,stages=("validation","test")):
    fr, fingerprint=check(root,source)
    receipt=dict(freeze_sha256=fingerprint,python=sys.version,executable=sys.executable,platform=platform.platform(),
                sklearn=sklearn.__version__,numpy=np.__version__,selections=52,trained_models=44,refit=False,stages={})
    for stage in stages:
        path=root/"results/training"/(stage+"_predictions.csv.gz")
        expected=generate(root,stage,fr)
        saved=pd.read_csv(path,dtype={k:str for k in KEY},keep_default_na=False,float_precision="round_trip")
        delta=compare(saved,expected)
        if stage=="validation":
            validate_selection(root,source,expected)
        receipt["stages"][stage]=dict(rows=len(expected),max_abs_difference=delta,sha256=sha(path))
        print(stage,len(expected),"replayed, maximum difference",delta,flush=True)
        del saved
    receipt["status"]="passed"
    return expected,receipt
