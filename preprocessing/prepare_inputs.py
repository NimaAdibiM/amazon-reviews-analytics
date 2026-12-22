"""Consume the exact completed E5 ZIP, never fit a language model here."""
import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "phase 2/output"
ARCHIVE = ROOT / "text_embeddings/e5/output/e5_embeddings_full.zip"
ZIP_SHA = "4d95b58a367e1568c74d70c756e74dc4bb8e8b6e34726498b619e31f5411e40c"
K = 384
STAGES = ("train", "validation", "test")
KEY = ["category", "parent_asin"]
BINARY = {"no_time_variation", "all_early_text_missing"}
B2 = ["early_low_star_share", "rating_mean", "rating_sd"]
def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def numeric_state(raw, train_mask, names):
    params = {}
    output_names = []
    for j, field in enumerate(names):
        train = raw[train_mask, j].astype(np.float64)
        observed = train[np.isfinite(train)]
        missing = len(train) - len(observed)
        keep = bool(len(observed) and observed.min() != observed.max())
        indicator = 0 < missing < len(train)
        cfg = {"keep":keep, "indicator":indicator, "missing_in_train":missing}
        if keep:
            output_names.append(field)
            if field in BINARY:
                if not np.isin(observed,[0,1]).all():
                    raise ValueError(f"Invalid binary values for {field}")
                cfg["fill"] = float(observed.sum() > len(observed)/2)
            else:
                cfg["center"] = cfg["fill"] = float(observed.mean())
                cfg["scale"] = float(observed.std())
        if indicator:
            output_names.append(field + "__missing")
        params[field] = cfg
    return params, output_names


def write_stage(stage_dir, frame, raw, names, params, count, mask):
    stage_dir.mkdir()
    frame.loc[mask, ["early_low_star_share"]].to_csv(stage_dir / "keys.csv.gz", compression={"method":"gzip","mtime":0})
    shape = (int(mask.sum()), count)
    matrices = {family: np.lib.format.open_memmap(stage_dir / (family + ".npy"), mode="w+",
                dtype=np.float32, shape=shape) for family in ("linear", "hgb")}
    new_missing = {}
    i = 0
    for j, name in enumerate(names):
        col = raw[mask, j]
        miss = np.isnan(col)
        cfg = params[name]
        if cfg["missing_in_train"] == 0 and miss.any():
            new_missing[name] = int(miss.sum())
        if cfg["keep"]:
            matrices["hgb"][:, i] = col
            dense = np.where(miss, cfg["fill"], col).astype(np.float64)
            if "center" in cfg:
                dense = (dense - cfg["center"]) / cfg["scale"]
            if not np.isfinite(dense.astype(np.float32)).all():
                raise ValueError(f"Infinite or missing scaled value: {name}")
            matrices["linear"][:, i] = dense
            i += 1
        if cfg["indicator"]:
            for matrix in matrices.values():
                matrix[:, i] = miss
            i += 1
    for matrix in matrices.values():
        matrix.flush()
    if i != count:
        raise ValueError("Incomplete matrix")
    return dict(shape=list(shape), new_missing=new_missing,
                sha256={p.name:digest(p) for p in sorted(stage_dir.iterdir())})


def category_inputs(category, z, manifest, features, routes, contract, cache):
    assignment = routes.loc[category, "split"]
    if assignment.value_counts().to_dict() != manifest["counts"][category]:
        raise ValueError(f"{category} split counts differ")
    keep = assignment[assignment.isin(STAGES)].sort_index()
    stages = keep.to_numpy()
    frame = features.loc[category].reindex(keep.index)
    missing = features.loc[category, "all_early_text_missing"].reindex(assignment.index).to_numpy()
    seen = np.zeros(len(assignment), dtype=bool)
    embedding = np.empty((len(keep), K), dtype=np.float32)
    shards = [r for r in manifest["files"] if r["category"] == category]
    for r in shards:
        name = r["file"]
        payload = z.read(name)
        if (json.loads(z.read(name[:-4]+".json")) != r or
                hashlib.sha256(payload).hexdigest() != r["sha256"]):
            raise ValueError(f"Shard digest or receipt mismatch: {name}")
        with np.load(io.BytesIO(payload), allow_pickle=False) as shard:
            ids, x = shard["parent_asin"], shard["vectors"]
        if (ids.shape != (r["rows"],) or ids.dtype.kind != "U" or
                x.shape != (len(ids), K) or x.dtype != np.float32 or not np.isfinite(x).all()):
            raise ValueError(f"Bad shard schema: {name}")
        idx = assignment.index.get_indexer(ids)
        if (idx < 0).any() or seen[idx].any() or len(np.unique(idx)) != len(idx):
            raise ValueError(f"Duplicate or unknown key: {name}")
        seen[idx] = True
        norms = np.linalg.norm(x, axis=1)
        empty = norms == 0
        if (empty.sum() != r["empty_text_rows"] or not np.array_equal(empty, missing[idx])
                or not np.allclose(norms[~empty], 1, atol=1e-5, rtol=0)):
            raise ValueError(f"Vector norm or text availability mismatch: {name}")
        positions = keep.index.get_indexer(ids)
        used = positions >= 0
        embedding[positions[used]] = x[used]
    if not seen.all():
        raise ValueError(f"Incomplete E5 coverage for {category}")
    e5 = dict(rows_checked=len(assignment), shards=len(shards), dimension=K,
              used=len(keep), excluded=len(assignment)-len(keep), encoder=manifest["encoder"])
    blocks = contract["blocks"]
    structured = blocks["rating"] + blocks["timing"] + blocks["purchase"]
    numeric = structured + blocks["text"]
    vectors = [f"e5_{i:03d}" for i in range(K)]
    names = numeric + vectors
    raw = np.empty((len(frame), len(names)), dtype=np.float32, order="F")
    raw[:, len(numeric):] = embedding
    del embedding
    transforms = contract["numeric_pre_transforms_before_scaling"]
    for j, name in enumerate(numeric):
        col = frame[name].to_numpy(dtype=np.float64)
        if np.isinf(col).any():
            raise ValueError(f"Infinite input: {name}")
        rule = transforms.get(name, "identity")
        if rule == "log1p":
            if (col < 0).any():
                raise ValueError(f"Negative interval: {name}")
            col = np.log1p(col)
        elif rule == "signed_log1p":
            col = np.sign(col) * np.log1p(np.abs(col))
        elif rule != "identity":
            raise ValueError(f"Unknown transform: {rule}")
        raw[:, j] = col
    params, output = numeric_state(raw, stages == "train", names)
    arms = {"S":structured, "T":blocks["text"]+vectors, "ST":names, "B2":B2, "B2+T":B2+blocks["text"]+vectors}
    index = {name:i for i,name in enumerate(output)}
    arms = {arm:[index[out] for field in fields for out in (field,field+"__missing") if out in index] for arm,fields in arms.items()}
    parts = {s:write_stage(cache / s, frame, raw, names, params, len(output), stages == s) for s in STAGES}
    return dict(category=category, e5=e5, numeric_train_rows=int((stages=="train").sum()),
                fit_split="train", parts=parts, deterministic_numeric_transforms=transforms, params=params,
                arm_indices=dict(linear=arms,hgb=arms), output_names=dict(linear=output,hgb=output))


def run(source=SOURCE, archive=ARCHIVE, out=ROOT/"preprocessing", recorded_prepare_code=None):
    if recorded_prepare_code is not None:
        import sys
        sys.path.insert(0,str(ROOT))
        from audit.layout_integrity import verify_source
        verify_source(ROOT,"preprocessing/prepare_inputs.py",recorded_prepare_code)
    out.mkdir(parents=True,exist_ok=True)
    assignments = ROOT/"data_split/assignments.csv.gz"
    if digest(archive) != ZIP_SHA:
        raise ValueError("Expected the supplied full E5 archive. Check name, version and integrity.")
    with zipfile.ZipFile(archive) as z:
        m = json.loads(z.read("manifest.json"))
        config = json.loads(z.read("run_config.json"))
        if (m["status"]!="complete" or m["scope"]!="all" or not m["frozen"] or m["encoder"]["stub"]
            or m["rows"]!=517707 or m["dimension"]!=K or not all(m[k]==v for k,v in config.items())
            or m["source"]["assignments_sha256"]!=digest(assignments)):
            raise ValueError("E5 run or split identity mismatch")
        cats = sorted(m["counts"])
        for c in cats:
            if digest(source/"review_stage"/c/"reviews_cohort.jsonl")!=m["source"]["cohort_sha256"][c]:
                raise ValueError(f"Cohort mismatch: {c}")
        inputs = ["features.csv.gz","feature_contract.json","labels.csv.gz"]
        upstream = json.loads((source/"manifest.json").read_text())
        sources = {f:digest(source/f) for f in inputs}
        if any(sources[f]!=upstream[f]["sha256"] for f in inputs):
            raise ValueError("Phase 2 manifest mismatch")
        sources.update(assignments=digest(assignments),e5_zip=ZIP_SHA,prepare_code=recorded_prepare_code or digest(__file__))
        contract = json.loads((source/"feature_contract.json").read_text())
        cols = KEY + sum(contract["blocks"].values(), [])
        features = pd.read_csv(source/"features.csv.gz", usecols=cols, dtype={k:str for k in KEY},
                    keep_default_na=False, na_values={k:[""] for k in cols[2:]}).set_index(KEY, verify_integrity=True)
        routes = pd.read_csv(assignments, usecols=KEY+["split"], dtype=str, keep_default_na=False).set_index(KEY, verify_integrity=True)
        if len(routes)!=m["rows"] or len(features)!=len(routes) or not routes.index.isin(features.index).all():
            raise ValueError("Assignment and feature keys differ")
        schemas = {}
        for c in cats:
            final = out/"cache"/c
            ev = out/"evidence"/c/"schema.json"
            if ev.exists() or final.exists():
                state = json.loads(ev.read_text())
                if state["sources"]!=sources or any(digest(final/s/f)!=h for s in STAGES for f,h in state["parts"][s]["sha256"].items()):
                    raise ValueError(f"Refusing to overwrite an incompatible cache for {c}")
            else:
                with tempfile.TemporaryDirectory(dir=out) as scratch:
                    cache = Path(scratch)/"cache"
                    cache.mkdir()
                    state = category_inputs(c,z,m,features,routes,contract,cache)
                    state.update(sources=sources, sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__)
                    final.parent.mkdir(exist_ok=True)
                    os.replace(cache,final)
                    write_json(ev,state)
            schemas[c]=digest(ev)
            print(c, state["e5"]["rows_checked"], "checked,",state["e5"]["used"],"used",flush=True)
        receipt=dict(categories=cats,sources=sources,schemas=schemas,representation="multilingual-e5-small/384",
                     rows=m["rows"],shards=len(m["files"]),counts=m["counts"],aggregation=m["aggregation"])
        target=out/"evidence/complete.json"
        if target.exists() and json.loads(target.read_text())!=receipt:
            raise ValueError("Preparation identity changed")
        write_json(target,receipt)

if __name__=="__main__":
    run()
