"""Extract and verify the frozen Phase 2 E5 product representation for Phase 3."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
from itertools import count, islice
import json
from pathlib import Path
import sys
import time

import numpy as np


REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CATEGORIES = ("All_Beauty", "Appliances", "Beauty_and_Personal_Care", "Electronics")
DIMS = 384


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def assignments(path):
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            key = record["category"], record["parent_asin"]
            split = record["split"]
            if key in rows or split not in ("train", "validation", "test", "excluded"):
                raise ValueError(f"Invalid assignment: {key}")
            rows[key] = (int(record["t5_utc_ms"]), split)
    if {category for category, _ in rows} != set(CATEGORIES):
        raise ValueError("Unexpected category set")
    return rows


def read_block(path, rows):
    with np.load(path, allow_pickle=False) as artifact:
        ids = artifact["parent_asin"]
        vectors = artifact["vectors"]
    if ids.tolist() != [row["parent_asin"] for row in rows]:
        raise ValueError(f"Key order mismatch: {path}")
    if vectors.dtype != np.float32 or vectors.shape != (len(rows), DIMS) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid vectors: {path}")
    zero = np.asarray([not any(row["mask"]) for row in rows])
    if np.any(vectors[zero] != 0) or not np.allclose(np.linalg.norm(vectors[~zero], axis=1), 1, atol=1e-4):
        raise ValueError(f"Normalization/missing text mismatch: {path}")
    return int(zero.sum())


def write_block(path, rows, vectors):
    tmp = path.with_suffix(".tmp")
    ids = np.asarray([row["parent_asin"] for row in rows], dtype=str)
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, parent_asin=ids, vectors=vectors)
    tmp.replace(path)


def embeddings(rows, backend, encode_products):
    encoded = encode_products(rows, backend, chunking=True)
    mask = encoded["mask"]
    sums = np.sum(encoded["vectors"], axis=1)
    means = sums / np.maximum(mask.sum(axis=1, keepdims=True), 1)
    lengths = np.linalg.norm(means, axis=1, keepdims=True)
    return (means / np.where(lengths > 0, lengths, 1)).astype(np.float32)


def run(args):
    sys.path.insert(0, str(args.phase2.resolve()))
    from feature_representation.contracts import cohort_rows
    from feature_representation.semantic import SentenceBackend, encode_products, model_identity
    import torch

    if args.device == "cpu" and args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    assignments_file = args.assignments.resolve()
    scope = "pilot" if args.pilot else args.scope
    routes = assignments(assignments_file)
    cohort_paths = {
        cat: args.phase2 / "output" / "review_stage" / cat / "reviews_cohort.jsonl"
        for cat in CATEGORIES
    }
    config = dict(model_dir=str(args.model_dir), batch_size=args.batch_reviews,
                  device=args.device, normalize=True, seed=42)
    model = model_identity("e5", config)
    identity_file = args.phase2 / "GitHub_Handoff/repo_files/reports/phase2_evidence/MODEL_IDENTITIES.json"
    archived_model = json.loads(identity_file.read_text())["e5"]
    if model["revision"] != REVISION or model["model_files_hash"] != archived_model["model_files_hash"]:
        raise ValueError("E5 model does not match the Phase 2 snapshot")
    backend = SentenceBackend("e5", config)
    if backend.dimension != DIMS:
        raise ValueError("Unexpected embedding dimension")
    source = dict(assignments_sha256=sha(assignments_file),
                  cohort_sha256={cat: sha(p) for cat, p in cohort_paths.items()},
                  preparation_sha256={name: sha(args.phase2 / name) for name in (
                      "features.py", "feature_representation/contracts.py", "feature_representation/semantic.py")},
                  script_sha256=sha(Path(__file__)))
    expected = {key for key, value in routes.items() if scope != "assigned" or value[1] != "excluded"}
    state = dict(scope=scope, source=source, encoder=backend.identity, dimension=DIMS,
                 input="early title and body per review", seed=42, frozen=True,
                 aggregation="mean of observed review embeddings, then L2; zero if all texts empty",
                 long_text="exact token chunks with token-count weighting", dtype="float32",
                 batch_reviews=args.batch_reviews, shard_size=args.shard_size,
                 pilot_products_per_category=args.pilot, cpu_threads=args.cpu_threads)
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / "run_config.json"
    if receipt.exists():
        if json.loads(receipt.read_text()) != state:
            raise ValueError("Configuration changed. Choose a new output directory.")
    else:
        write_json(receipt, state)

    seen, counts, files = set(), Counter(), []
    start = time.perf_counter()
    for category, path in cohort_paths.items():
        def selected():
            for _, row in cohort_rows(path):
                key = row["category"], row["parent_asin"]
                if row["category"] != category or key not in routes or row["timestamps"][-1] != routes[key][0]:
                    raise ValueError(f"Cohort does not match Phase 3: {key}")
                if key not in expected:
                    continue
                if key in seen:
                    raise ValueError(f"Duplicate key: {key}")
                seen.add(key)
                counts[(category, routes[key][1])] += 1
                yield row

        chunks = selected()
        if args.pilot:
            chunks = islice(chunks, args.pilot)
        for i in count():
            block = list(islice(chunks, args.shard_size))
            if not block:
                break
            destination = args.output / f"{category}-{i:04d}.npz"
            digest_file = destination.with_suffix(".json")
            if digest_file.exists():
                entry = json.loads(digest_file.read_text())
                if sha(destination) != entry["sha256"]:
                    raise ValueError(f"Shard digest differs: {destination}. Remove this shard and its receipt to rebuild.")
                zero = read_block(destination, block)
                if entry["rows"] != len(block) or entry["empty_text_rows"] != zero:
                    raise ValueError(f"Shard receipt does not match: {destination}")
            else:
                write_block(destination, block, embeddings(block, backend, encode_products))
                zero = read_block(destination, block)
                entry = dict(file=destination.name, category=category, rows=len(block),
                             empty_text_rows=zero, sha256=sha(destination))
                write_json(digest_file, entry)
            files.append(entry)
            print(f"{category} shard {i + 1} | total {len(seen):,} | {time.perf_counter()-start:.1f}s", flush=True)

    if not args.pilot and seen != expected:
        raise ValueError(f"Missing {len(expected-seen)} cohort rows")
    if args.pilot and len(seen) != args.pilot * len(CATEGORIES):
        raise ValueError("Pilot is incomplete")
    if sum(f["rows"] for f in files) != len(seen):
        raise ValueError("Shard row counts failed reconciliation")
    write_json(args.output / "manifest.json", dict(**state, status="complete", rows=len(seen), files=files,
               counts={cat:{s: n for (c,s),n in counts.items() if c == cat} for cat in CATEGORIES},
               invocation_seconds=time.perf_counter()-start))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase2", type=Path, required=True)
    cli.add_argument("--assignments", type=Path, required=True)
    cli.add_argument("--model-dir", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--scope", choices=("all", "assigned"), default="all")
    cli.add_argument("--pilot", type=int, default=0, help="Encode only this many products per category for a timing check")
    cli.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    cli.add_argument("--cpu-threads", type=int, default=4)
    cli.add_argument("--batch-reviews", type=int, default=12)
    cli.add_argument("--shard-size", type=int, default=2048)
    args = cli.parse_args()
    if args.pilot < 0 or min(args.batch_reviews, args.shard_size, args.cpu_threads) < 1:
        cli.error("Invalid pilot, batch, shard or thread size")
    run(args)
