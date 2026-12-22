"""Verify the complete E5 run and package only the embeddings and receipts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from extract_e5 import DIMS, REVISION, assignments, sha


def run(output, assignment_path, archive):
    routes = assignments(assignment_path)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["status"] != "complete" or manifest["scope"] != "all"
        or manifest["pilot_products_per_category"] != 0
        or manifest["rows"] != 517707 or len(routes) != 517707
        or manifest["encoder"]["revision"] != REVISION or manifest["dimension"] != DIMS
        or manifest["source"]["assignments_sha256"] != sha(assignment_path)):
        raise ValueError("Expected the complete 517,707-row E5 run on the original Phase 3 assignments")

    seen, counts, members = set(), Counter(), [manifest_path, output / "run_config.json"]
    config = json.loads(members[1].read_text(encoding="utf-8"))
    if any(manifest.get(k) != v for k, v in config.items()):
        raise ValueError("Run configuration differs from the manifest")

    for entry in manifest["files"]:
        category, name = entry["category"], entry["file"]
        if Path(name).name != name or not name.endswith(".npz"):
            raise ValueError(f"Invalid shard name: {name}")
        shard = output / name
        receipt = shard.with_suffix(".json")
        if sha(shard) != entry["sha256"] or json.loads(receipt.read_text(encoding="utf-8")) != entry:
            raise ValueError(f"Invalid shard digest or receipt: {name}")
        with np.load(shard, allow_pickle=False) as data:
            ids, vectors = data["parent_asin"], data["vectors"]
        if ids.ndim != 1 or ids.dtype.kind != "U" or len(ids) != entry["rows"]:
            raise ValueError(f"Invalid ID column: {name}")
        if vectors.dtype != np.float32 or vectors.shape != (len(ids), DIMS) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid vectors: {name}")
        zero = np.all(vectors == 0, axis=1)
        if int(zero.sum()) != entry["empty_text_rows"] or not np.allclose(
            np.linalg.norm(vectors[~zero], axis=1), 1, atol=1e-4
        ):
            raise ValueError(f"Invalid vector norm: {name}")
        for parent in ids.tolist():
            key = category, parent
            if key not in routes or key in seen:
                raise ValueError(f"Unknown or duplicate key: {key}")
            seen.add(key)
            counts[category, routes[key][1]] += 1
        members.extend((shard, receipt))

    observed = {cat: {s: n for (c, s), n in counts.items() if c == cat} for cat in manifest["counts"]}
    if seen != routes.keys() or observed != manifest["counts"]:
        raise ValueError("E5 keys or split counts do not match assignments")
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(".partial")
    with ZipFile(temporary, "w", compression=ZIP_STORED, allowZip64=True) as bundle:
        for member in members:
            bundle.write(member, member.name)
    with ZipFile(temporary) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("ZIP verification failed")
    temporary.replace(archive)
    print(f"PASS: {len(seen):,} unique keys, {DIMS} dimensions")
    print(f"Archive: {archive.resolve()}")
    print(f"SHA256: {sha(archive)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="Directory of the completed extraction")
    cli.add_argument("--assignments", type=Path, required=True)
    cli.add_argument("--archive", type=Path, required=True)
    args = cli.parse_args()
    run(args.output, args.assignments, args.archive)
