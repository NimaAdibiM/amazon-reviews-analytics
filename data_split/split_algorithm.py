import hashlib
from math import lcm
from pathlib import Path

import numpy as np
import pandas as pd

from split_contract import CATS, DATES, KEY, STAGES, VERSION, clocks, require, sha


def month_boundaries(times):
    low = np.datetime64(int(times[DATES[0]].min()), "ms")
    high = np.datetime64(int(times[DATES[1]].max()), "ms")
    months = np.arange(low.astype("datetime64[M]"), high.astype("datetime64[M]") + 1,
                       dtype="datetime64[M]").astype("datetime64[ms]")
    return months[(months >= low) & (months <= high)].astype("int64")


def assign(first, last, b1, b2):
    return np.select([last < b1, (first >= b1) & (last < b2), first >= b2],
                     STAGES, default="excluded")


def optimize(frame, end):
    times = clocks(frame, end)
    bounds = month_boundaries(times)
    groups = times.groupby(level="parent_asin")
    first = groups[DATES[0]].transform("min").to_numpy()
    last = groups[DATES[1]].transform("max").to_numpy()
    cat = pd.Categorical(times.index.get_level_values("category"), categories=CATS).codes.astype(np.int64)
    totals = np.bincount(cat, minlength=4)
    require(totals.min() > 0, "Missing eligible category")
    scale = lcm(*map(int, totals))
    weights = [scale // int(n) for n in totals]
    m = len(bounds)
    start = np.searchsorted(bounds, first, side="right")
    finish = np.searchsorted(bounds, last, side="right")
    def histogram(bins):
        return np.bincount(bins * 4 + cat, minlength=(m + 1) * 4).reshape(-1, 4)
    train = histogram(finish).cumsum(axis=0)
    test = totals - histogram(start).cumsum(axis=0)
    by_start = np.argsort(start, kind="stable")
    offsets = np.searchsorted(start[by_start], np.arange(m + 1))
    remaining = histogram(finish)
    best = None
    valid = 0
    for i in range(m - 1):
        removed = by_start[offsets[i]:offsets[i + 1]]
        np.add.at(remaining, (finish[removed], cat[removed]), -1)
        val = remaining.cumsum(axis=0)
        for j in range(i + 1, m):
            counts = np.stack((train[i], val[j], test[j]))
            if counts.min() == 0:
                continue
            valid += 1
            deviations = np.abs(20 * counts - np.array([[14], [3], [3]]) * totals).sum(axis=0)
            score = sum(int(d) * w for d, w in zip(deviations, weights))
            candidate = (score, -int(counts.sum()), i, j)
            if best is None or candidate < best:
                best = candidate
    require(best is not None, f"No feasible UTC month pair among {m * (m-1)//2} pairs")
    score, _, i, j = best
    b1, b2 = map(int, (bounds[i], bounds[j]))
    result = times.copy()
    result["split"] = assign(first, last, b1, b2)
    cross1 = (first < b1) & (last >= b1)
    cross2 = (first < b2) & (last >= b2)
    result["reason"] = np.select([cross1 & cross2, cross1, cross2],
                                 ["group_spans_both", "group_spans_b1", "group_spans_b2"], default="")
    individual = assign(times[DATES[0]].to_numpy(), times[DATES[1]].to_numpy(), b1, b2)
    crosses = pd.Series(individual == "excluded", index=times.index).groupby(level="parent_asin").transform("any")
    result["cause"] = np.select([(result.split == "excluded") & crosses, result.split == "excluded"],
                                ["member_window_crosses", "members_in_different_periods"], default="")
    overlap = int((result.groupby(level="parent_asin").split.nunique() > 1).sum())
    require(overlap == 0, "Parent leakage")
    summary = {}
    counts = result.reset_index().groupby(["category", "split"]).parent_asin.agg(["size", "nunique"])
    for idx, category in enumerate(CATS):
        parts = {}
        for stage in (*STAGES, "excluded"):
            n, parents = map(int, counts.loc[(category, stage)]) if (category, stage) in counts.index else (0, 0)
            parts[stage] = dict(rows=n, parents=parents, fraction_of_eligible=n/int(totals[idx]))
            if stage in ("validation", "test"):
                parts[stage]["below_planning_738"] = parents < 738
        summary[category] = dict(eligible=int(totals[idx]), parts=parts)
    excluded = result[result.split == "excluded"].reset_index()
    reasons = excluded.groupby(["category", "reason", "cause"]).size().rename("rows").reset_index().to_dict("records")
    all_parts = {s:dict(rows=int((result.split==s).sum()),
                        parents=result[result.split==s].index.get_level_values("parent_asin").nunique())
                 for s in (*STAGES,"excluded")}
    report = dict(version=VERSION, algorithm_sha256=sha(Path(__file__)),
                  input_clocks_sha256=hashlib.sha256(times.to_csv(lineterminator="\n").encode()).hexdigest(),
                  key=KEY, coverage_end_utc_ms=end, bounds_ms=[b1, b2],
                  bounds_utc=[str(np.datetime64(b, "ms"))+"Z" for b in (b1, b2)],
                  objective=score/(80*scale), exact_score=[score, 80*scale],
                  tie="min exact objective, max retained rows, earliest b1 then b2",
                  pairs=m*(m-1)//2, feasible_pairs=valid, categories=summary, exclusions=reasons,
                  parts=all_parts, rows=len(times), global_parents=groups.ngroups, overlap_parents=overlap)
    return result, report
