"""Freeze phase-3 population and calendar split without reading target values."""
import argparse
import json
from pathlib import Path

import pandas as pd

from split_algorithm import optimize
from split_contract import CATS, DATES, KEY, require, sha


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def build(root, out):
    src = Path(__file__).resolve().parent / "sources"
    out.mkdir(exist_ok=True, parents=True)
    metadata = read(root / "manifest.json")
    for name, entry in metadata.items():
        path = root / name
        require(path.parent == root and path.stat().st_size == entry["bytes"] and
                sha(path) == entry["sha256"], f"Phase-2 manifest mismatch: {name}")
    phase2 = read(root / "run_summary.json")
    require(phase2["scope"] == "entire_supplied_dataset_files", "Full export required")
    phase1 = read(src / "phase1_manifest.json")
    require(phase1["mode"] == "full" and phase1["status"] == "complete", "Incomplete EDA")
    checks = {a["path"]: a["sha256"] for a in read(src / "phase1_ARTIFACT_CHECKSUMS.json")["artifacts"]}
    policy_file = src / "phase1_cohort_policy_comparison.json"
    require(sha(policy_file) == checks["cohort_policy_comparison.json"], "Policy receipt")
    policy = read(policy_file)["policy_comparison"]
    frame = pd.read_csv(root / "labels.csv.gz", usecols=KEY + DATES, dtype=str,
                        keep_default_na=False)
    coverage, counts = {}, {}
    for c in CATS:
        export = src / (c + "_univariate.json")
        require(sha(export) == checks[c + "/univariate.json"], "EDA coverage receipt")
        eda = read(export)
        require(eda["scope"] == phase2["scope"] and eda["category"] == c, "EDA scope mismatch")
        raw = next(x for x in phase1["processed_inputs"] if x["category"] == c and x["role"] == "reviews")
        require(raw["scanned_content_sha256"] == phase2["inputs"][c]["reviews"]["source_sha256"],
                "Historical/current raw-file hashes differ")
        rev = eda["reviews"]
        coverage[c] = dict(raw_sha256=raw["scanned_content_sha256"], latest_ms=rev["time_max_raw"],
                           latest_utc=rev["time_max_utc"], earliest_ms=rev["time_min_raw"],
                           raw_rows=rev["total"])
        sub = frame[frame.category == c]
        require(sub.t15_utc_ms.astype("int64").le(coverage[c]["latest_ms"]).all() and
                sub.t5_utc_ms.astype("int64").ge(coverage[c]["earliest_ms"]).all(),
                "Category timestamps outside observed range")
        primary = policy[c]["exclude_eligible_products"]
        retained = policy[c]["retain_eligible_products"]
        require(retained == len(sub) == sum(phase2["category_splits"][c].values()), "Cohort count mismatch")
        counts[c] = dict(phase1_exclude=primary, phase1_retain=retained, current_rows=len(sub),
                         retained_difference=retained-primary)
    history_file = src / "historical_keys.csv"
    historical = read(src / "historical_receipt.json")
    require(sha(history_file) == historical["keys_sha256"] and historical["population_document_sha256"] ==
            metadata["text_documents.csv.gz"]["sha256"], "Historical input receipt mismatch")
    history = pd.read_csv(history_file, dtype=str, keep_default_na=False)
    require(history.parent_asin.nunique() == len(history) == historical["unique_parents"] == 512,
            "Unexpected historical study population")
    end = max(row["latest_ms"] for row in coverage.values())
    assigned, report = optimize(frame, end)
    matches = history.merge(assigned.reset_index()[KEY + ["split"]], on=KEY, how="left", validate="1:1")
    require(matches.split.notna().all(), "Historical product missing in current population")
    require(matches.category.value_counts().eq(128).all(), "Historical balance")
    matches.to_csv(out / "historical_exposure.csv", index=False, lineterminator="\n")
    overlap = matches.split.value_counts().to_dict()
    require(report["overlap_parents"] == 0 and sum(x["rows"] for x in report["parts"].values()) == len(frame),
            "Unreconciled split")
    split_file = out / "assignments.csv.gz"
    assigned.to_csv(split_file, lineterminator="\n", compression=dict(method="gzip", mtime=0, compresslevel=5))
    report.update(scope="entire_supplied_dataset_files", cohort_policy="phase2_retention",
                  cohort_counts=counts, reconciliation_scope="Aggregate archived exclude/retain counts; original per-ID phase-1 lists not distributed.",
                  assignments_sha256=sha(split_file), phase2_manifest_sha256=sha(root / "manifest.json"),
                  coverage=coverage, coverage_definition="Latest timestamp observed in each complete raw review file; the union ends at the maximum. All category clocks validated against their own range.",
                  historical_parents=512, historical_parent_counts=overlap,
                  historical_exposure_policy="Retain primary split. Flag previously studied parents for a sensitivity analysis excluding historical parents at evaluation.",
                  test_labels_used_to_choose_bounds=False, historical_keys_sha256=sha(history_file))
    dump(out / "manifest.json", report)
    print(json.dumps({key:report[key] for key in ["bounds_utc","parts","historical_parent_counts"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    build(args.phase2, args.out)
