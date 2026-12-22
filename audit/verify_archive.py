"""Check archived evidence without loading serialized models or retraining."""
import argparse
import sys
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit.layout_integrity import verify_source
OUT = ROOT / "results/training"
EVAL = ROOT / "results/evaluation"
KEY = ["category", "parent_asin"]
CATS = ["All_Beauty", "Appliances", "Beauty_and_Personal_Care", "Electronics"]
ARMS = {"baseline": ["B0", "B1"], "linear": ["B2", "B2+T", "S", "T", "ST"],
        "hgb": ["S", "T", "ST"], "mlp": ["S", "T", "ST"]}
MODELS = {(f, a) for f, aa in ARMS.items() for a in aa}

def require(condition, description):
    if not condition:
        raise ValueError(description)

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def match(p, expected):
    require(sha(p) == expected, f"SHA-256 mismatch: {p}")

def csv(p, **kwargs):
    return pd.read_csv(p, dtype={k: str for k in KEY}, **kwargs)

def metrics(y, p):
    errors = p - y
    return {"mae": np.abs(errors).mean(), "rmse": np.sqrt(np.mean(errors ** 2)),
            "bias": errors.mean(), "r2": 1 - np.sum(errors ** 2) / np.sum((y - y.mean()) ** 2)}

def run(source=None):
    f = read(OUT / "freeze.json")
    identity = read(OUT / "training_identity.json")
    match(OUT / "freeze.json", read(ROOT / "results/training/freeze_lock.json")["sha256"])
    match(OUT / "training_identity.json", f["identity"])
    require(len(f["models"]) == 96 and len(f["trial_files"]) == 352, "Freeze inventory size")
    for key in ("models", "trial_files"):
        for name, expected in f[key].items():
            match(OUT / name, expected)
    for file, key in [("models.py", "training_code"), ("run.py", "runner_code"), ("frozen.py", "gate_code")]:
        verify_source(ROOT, "training/" + file, identity[key])
    receipt = read(EVAL / "evaluation_receipt.json")
    match(ROOT / "preprocessing/evidence/complete.json", f["preparation"])
    prep = read(ROOT / "preprocessing/evidence/complete.json")
    manifest = read(ROOT / "data_split/manifest.json")
    match(ROOT / "data_split/assignments.csv.gz", prep["sources"]["assignments"])
    verify_source(ROOT, "preprocessing/prepare_inputs.py", prep["sources"]["prepare_code"])
    for c, h in f["schemas"].items():
        match(ROOT / "preprocessing/evidence" / c / "schema.json", h)
        schema = read(ROOT / "preprocessing/evidence" / c / "schema.json")
        require(schema["fit_split"] == "train" and schema["e5"]["dimension"] == 384, c)
        for block in ("linear", "hgb"):
            for arm, indices in schema["arm_indices"][block].items():
                names = [schema["output_names"][block][i] for i in indices]
                require(sum(x.startswith("e5_") for x in names) == (384 if "T" in arm else 0), arm)
    for name, expected in receipt["outputs"].items():
        match(EVAL / (name + ".csv"), expected)
    for name in ("freeze.json", "test_predictions.csv.gz"):
        match(OUT / name, receipt["sha256"][name])
    match(ROOT / "data_split/assignments.csv.gz", receipt["sha256"]["assignments.csv.gz"])
    match(OUT / "validation_predictions.csv.gz", receipt["replay"]["stages"]["validation"]["sha256"])

    a = csv(ROOT / "data_split/assignments.csv.gz", keep_default_na=False)
    require(len(a) == 517707 and not a.duplicated(KEY).any(), "Assignment keys")
    counts = a["split"].value_counts().to_dict()
    require(counts == {"train": 347694, "validation": 68337, "test": 26355, "excluded": 75321}, counts)
    require(a.groupby("parent_asin").split.nunique().max() == 1, "Parent leakage")
    clocks = a.groupby("parent_asin").agg(t5=("t5_utc_ms", "min"), t15=("t15_utc_ms", "max"), split=("split", "first"))
    b1, b2 = manifest["bounds_ms"]
    expected = np.select([clocks.t15 < b1, (clocks.t5 >= b1) & (clocks.t15 < b2), clocks.t5 >= b2],
                         ["train", "validation", "test"], default="excluded")
    require(np.array_equal(expected, clocks.split), "Temporal bounds mismatch")
    trials = csv(EVAL / "validation_trials.csv")
    selected = csv(EVAL / "selected_models.csv")
    require(len(trials) == 352 and len(selected) == 44 and trials.groupby(["category", "family", "arm"]).size().eq(8).all(), "Trial coverage")
    require(trials.selected.sum() == 44, "Selection count")
    for key, part in trials.groupby(["category", "family", "arm"]):
        winner = part.sort_values(["mae_validation", "trial"]).iloc[0]
        require(bool(winner.selected), f"Wrong winner: {key}")
    test = None
    for stage, count in (("validation", 888381), ("test", 342615)):
        p = csv(OUT / f"{stage}_predictions.csv.gz", keep_default_na=False)
        require(len(p) == count and set(p.split) == {stage} and set(zip(p.family, p.arm)) == MODELS, stage)
        desired = pd.MultiIndex.from_frame(a.loc[a.split == stage, KEY]).sort_values()
        for _, v in p.groupby(["family", "arm"]):
            actual = pd.MultiIndex.from_frame(v[KEY]).sort_values()
            require(actual.equals(desired), f"{stage} prediction keys")
        require(np.isfinite(p.raw_prediction).all() and np.allclose(p.clipped_prediction, p.raw_prediction.clip(0, 1), atol=1e-12, rtol=0), f"{stage} clipping")
        if stage == "test":
            test = p
    print("PASS: frozen hashes, schema, all 352 trials, 44 winners, temporal/parent split and all prediction keys.")
    if source is not None:
        for n in ("features.csv.gz", "feature_contract.json", "labels.csv.gz"):
            match(source / n, prep["sources"][n])
        em = read(ROOT / "text_embeddings/e5/evidence/manifest.json")
        for c, h in em["source"]["cohort_sha256"].items():
            match(source / "review_stage" / c / "reviews_cohort.jsonl", h)
        truth = csv(source / "labels.csv.gz", usecols=KEY + ["future_low_share"])
        joined = test.merge(truth, on=KEY, validate="many_to_one", how="left")
        require(joined.future_low_share.notna().all(), "Unmatched labels")
        ref = csv(EVAL / "benchmark.csv").set_index(["family", "arm", "prediction", "scope"])
        seen = 0
        for (family, arm), part in joined.groupby(["family", "arm"]):
            for kind in ("raw", "clipped"):
                maes = []
                for scope in CATS + ["micro"]:
                    sub = part if scope == "micro" else part[part.category == scope]
                    vals = metrics(sub.future_low_share.to_numpy(), sub[kind + "_prediction"].to_numpy())
                    stored = ref.loc[(family, arm, kind, scope)]
                    require(int(stored.n) == len(sub), "Benchmark size")
                    for name, value in vals.items():
                        require(np.isclose(stored[name], value, rtol=0, atol=1e-9), f"Metric mismatch: {family}/{arm}/{scope}/{name}")
                    if scope != "micro":
                        maes.append(vals["mae"])
                    seen += 1
                require(np.isclose(ref.loc[(family, arm, kind, "macro"), "mae"], np.mean(maes), rtol=0, atol=1e-9), "Macro MAE")
                seen += 1
        require(seen == len(ref) == 156, "Benchmark rows")
        print("PASS: 156 raw/clipped benchmark rows independently recomputed from exact labels.")
    print("This check does not load frozen estimators or claim a new full replay.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Exact Phase 2 output directory; recompute benchmark.")
    args = parser.parse_args()
    run(args.source)
