"""Score frozen runs. All joins use category and parent_asin; legacy splits are ignored."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import sys
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"training"))
import frozen
import numpy as np
import pandas as pd

KEY = ["category", "parent_asin"]
CATS = ["All_Beauty", "Appliances", "Beauty_and_Personal_Care", "Electronics"]
ARMS = {"baseline": ["B0", "B1"], "linear": ["B2", "B2+T", "S", "T", "ST"],
        "hgb": ["S", "T", "ST"], "mlp": ["S", "T", "ST"]}
PAIRS = [("linear", "B2", "B2+T")] + [(f, "S", "ST") for f in ("linear", "hgb", "mlp")]


def read_keys(path, **kw):
    data = pd.read_csv(path, dtype={k: str for k in KEY}, **kw).set_index(KEY).sort_index()
    frozen.require(data.index.is_unique, path)
    return data


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scores(y, p):
    e = p - y
    denom = np.sum((y - y.mean())**2)
    return dict(n=len(y), mae=np.abs(e).mean(), rmse=np.sqrt(np.mean(e**2)), bias=e.mean(),
                r2=1-np.sum(e**2)/denom if np.unique(y).size > 1 else None,
                r2_reason="" if np.unique(y).size > 1 else "constant_target")


def keyed_delta(y, left, right):
    return np.abs(left-y) - np.abs(right-y)


def intervals(delta, index, repeats=2000, seed=42, arm_errors=None):
    """Use the SAME sampled global parents for every category, arm and contrast."""
    if arm_errors is not None:
        delta = np.column_stack([delta, *arm_errors.values()])
    parent_codes, parents = pd.factorize(index.get_level_values("parent_asin"), sort=True)
    cats = index.get_level_values("category")
    masks = [np.flatnonzero(cats == c) for c in CATS]
    if any(len(idx) == 0 for idx in masks):
        raise ValueError("Each category must contribute to Test")
    point = np.stack([delta[idx].mean(axis=0) for idx in masks])
    draws = np.empty((repeats, len(masks), delta.shape[1]))
    pooled = np.empty((repeats, delta.shape[1]))
    rng = np.random.default_rng(seed)
    for i in range(repeats):
        ids = rng.integers(len(parents), size=len(parents))
        weights = np.bincount(ids, minlength=len(parents))[parent_codes]
        counts = np.asarray([weights[idx].sum() for idx in masks])
        if not counts.all():
            raise ValueError("A bootstrap replicate had an empty category")
        for c, idx in enumerate(masks):
            draws[i,c] = np.einsum("i,ij->j", weights[idx], delta[idx]) / counts[c]
        pooled[i] = np.average(draws[i], axis=0, weights=counts)
    point_all = np.vstack((point, point.mean(axis=0), delta.mean(axis=0)))
    boot = np.concatenate((draws, draws.mean(axis=1, keepdims=True), pooled[:,None,:]), axis=1)
    summary, contrasts = [], []
    cat_pairs = list(itertools.combinations(range(4), 2))
    for j,(family,left,right) in enumerate(PAIRS):
        base = dict(family=family, without=left, with_text=right)
        for k, level in enumerate(CATS + ["macro", "micro"]):
            lo,hi = np.quantile(boot[:,k,j], [.025,.975])
            summary.append(dict(**base, scope=level, gain_mae=point_all[k,j], lower95=lo, upper95=hi))
        diff = np.asarray([point[a,j]-point[b,j] for a,b in cat_pairs])
        dist = np.column_stack([draws[:,a,j]-draws[:,b,j] for a,b in cat_pairs])
        se = dist.std(axis=0, ddof=1)
        use = se > 1e-14
        crit = float(np.quantile(np.max(np.abs((dist[:,use]-diff[use])/se[use]),axis=1),.95)) if use.any() else 0.
        for k,(a,b) in enumerate(cat_pairs):
            lo,hi = np.quantile(dist[:,k], [.025,.975])
            radius = crit*se[k] if use[k] else 0.
            contrasts.append(dict(**base, category_a=CATS[a], category_b=CATS[b], difference=diff[k],
                                  lower95=lo, upper95=hi, simultaneous_lower95=diff[k]-radius,
                                  simultaneous_upper95=diff[k]+radius, bootstrap_se=se[k], max_t_critical=crit))
    if arm_errors is None:
        return summary, contrasts
    marginal = []
    for j,(family,arm) in enumerate(arm_errors,start=len(PAIRS)):
        for k,level in enumerate(CATS+["macro","micro"]):
            lo,hi=np.quantile(boot[:,k,j],[.025,.975])
            marginal.append(dict(family=family,arm=arm,scope=level,mae=point_all[k,j],lower95=lo,upper95=hi))
    return summary, contrasts, marginal


def subgroups(data):
    return {"future_low_count": data.future_low_count.astype(str),
            "early_low_count": (data.early_low_star_share*5).round().astype(int).astype(str),
            "mean_body_words": pd.cut(data.body_words_mean, [-np.inf,10,50,100,np.inf],
                                      labels=["<=10","(10,50]","(50,100]",">100"]),
            "early_body_presence": np.where(data.body_missing_count > 0, "missing_at_least_one", "all_present"),
            "early_window_days": pd.cut(data.early_window_days, [-np.inf,7,30,180,np.inf],
                                        labels=["<=7","(7,30]","(30,180]",">180"])}


def evaluate(root, source, out):
    assignment_path = root/"data_split/assignments.csv.gz"
    freeze = root/"results/training/freeze.json"
    predictions = root/"results/training/test_predictions.csv.gz"
    pred, replay_receipt = frozen.replay(root,source)
    assignment = read_keys(assignment_path, usecols=KEY+["split"])
    idx = assignment.query("split == 'test'").index
    cols = ["early_low_star_share","body_words_mean","body_missing_count","early_window_days"]
    data = read_keys(source/"labels.csv.gz", usecols=KEY+["future_low_count","future_low_share"]).loc[idx].join(
        read_keys(source/"features.csv.gz", usecols=KEY+cols).loc[idx], validate="one_to_one")
    y = data.future_low_share.to_numpy()
    if data.isna().any().any() or not np.array_equal(data.future_low_count/10, y):
        raise ValueError("Incomplete truth or diagnostic features")
    if set(pred.split) != {"test"} or set(zip(pred.family,pred.arm)) != {(f,a) for f in ARMS for a in ARMS[f]}:
        raise ValueError("Unexpected stage or arms")
    metrics, groups, examples = [], [], []
    vectors = {}
    for (family, arm), frame in pred.groupby(["family","arm"]):
        frame = frame.set_index(KEY).sort_index()
        if not frame.index.equals(idx):
            raise ValueError(f"{family}/{arm} Test keys differ")
        raw, p = frame.raw_prediction.to_numpy(), frame.clipped_prediction.to_numpy()
        if not np.all(np.isfinite(raw)) or not np.allclose(p,np.clip(raw,0,1),rtol=0,atol=1e-12):
            raise ValueError("Invalid prediction")
        vectors[family,arm] = p
        for space, values in [("raw",raw),("clipped",p)]:
            parts = []
            for c in CATS:
                mask = idx.get_level_values(0) == c
                result = scores(y[mask],values[mask])
                parts.append(result["mae"])
                metrics.append(dict(family=family,arm=arm,prediction=space,scope=c,**result))
            metrics.append(dict(family=family,arm=arm,prediction=space,scope="micro",**scores(y,values)))
            metrics.append(dict(family=family,arm=arm,prediction=space,scope="macro",n=len(y),mae=np.mean(parts)))
    exposed = pd.read_csv(root/"data_split/historical_exposure.csv",dtype={"parent_asin":str}).query("split == 'test'")
    clean = ~idx.get_level_values("parent_asin").isin(exposed.parent_asin)
    sensitivity = []
    delta = []
    for family,left,right in PAIRS:
        a, b = vectors[family,left], vectors[family,right]
        d = keyed_delta(y,a,b)
        delta.append(d)
        point = []
        for level in CATS+["micro"]:
            keep = clean if level=="micro" else clean & (idx.get_level_values("category")==level)
            gain = float(d[keep].mean())
            if level!="micro":
                point.append(gain)
            sensitivity.append(dict(family=family,without=left,with_text=right,scope=level,n=int(keep.sum()),gain_mae=gain))
        sensitivity.append(dict(family=family,without=left,with_text=right,scope="macro",n=int(clean.sum()),gain_mae=np.mean(point)))
        detail = data.assign(y=y,pred_without=a,pred_with=b, gain=d,abs_without=np.abs(a-y),
                             abs_with=np.abs(b-y), bias_without=a-y,bias_with=b-y,
                             helped=(d>1e-12),harmed=(d< -1e-12)).reset_index()
        for axis, labels in subgroups(detail).items():
            part = detail.assign(bin=labels).groupby(["category","bin"], observed=True, sort=True)
            table = part.agg(n=("y","size"), mean_y=("y","mean"),mae_without=("abs_without","mean"),
                             mae_with=("abs_with","mean"),gain=("gain","mean"),bias_without=("bias_without","mean"),
                             bias_with=("bias_with","mean"),helped_share=("helped","mean"),harmed_share=("harmed","mean"))
            groups.append(table.reset_index().assign(family=family,without=left,with_text=right,axis=axis))
        for c, part in detail.groupby("category"):
            for name,col,ascending in [("largest_error_with","abs_with",False),("largest_error_without","abs_without",False),
                                       ("most_helped","gain",False),("most_harmed","gain",True)]:
                ordered = part.sort_values([col,"parent_asin"],ascending=[ascending,True]).head(5)
                examples.append(ordered.assign(family=family,without=left,with_text=right,ranking=name))
    intervals_by_scope, differences, marginal = intervals(np.column_stack(delta),idx,arm_errors={k:np.abs(v-y) for k,v in vectors.items()})
    out.mkdir(parents=True,exist_ok=True)
    tables = {"mae_intervals":pd.DataFrame(marginal),"sensitivity_excluding_exposed":pd.DataFrame(sensitivity),"benchmark":pd.DataFrame(metrics),"paired_gains":pd.DataFrame(intervals_by_scope),
              "category_contrasts":pd.DataFrame(differences),"error_groups":pd.concat(groups),
              "error_examples":pd.concat(examples)}
    for name, table in tables.items():
        table.to_csv(out/(name+".csv"), index=False)
    frozen.write(out/"replay_receipt.json",replay_receipt)
    receipt = dict(replay=replay_receipt,stage="test", n=len(y),parents=idx.get_level_values(1).nunique(), n_models=13,
                   bootstrap_replicates=2000,bootstrap_seed=42, cluster="global parent_asin",
                   simultaneous="six contrasts per comparison; max standardized absolute bootstrap deviation",
                   sha256={p.name:sha(p) for p in (freeze,predictions,assignment_path,source/"labels.csv.gz",source/"features.csv.gz")},
                   outputs={name:sha(out/(name+".csv")) for name in tables})
    (out/"evaluation_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    cli.add_argument("--source",type=Path,required=True)
    args = cli.parse_args()
    evaluate(args.root,args.source,args.root/"results/evaluation")
