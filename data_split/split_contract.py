"""Small input contract for the teammate's month-boundary optimizer."""
import hashlib
from pathlib import Path

import pandas as pd

CATS = ("All_Beauty", "Appliances", "Beauty_and_Personal_Care", "Electronics")
DATES = ["t5_utc_ms", "t15_utc_ms"]
KEY = ["category", "parent_asin"]
STAGES = ("train", "validation", "test")
VERSION = "phase3/1"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clocks(frame, end):
    require(set(frame) == set(KEY + DATES), "Only keys and clocks enter split")
    require(frame.category.isin(CATS).all(), "Unexpected category")
    require(frame.parent_asin.str.strip().ne("").all(), "Empty parent")
    require(not frame.duplicated(KEY).any(), "Duplicate product key")
    result = frame.set_index(KEY).sort_index()
    for name in DATES:
        require(result[name].str.fullmatch(r"-?\d+").all(), "Integer clock required")
        result[name] = pd.to_numeric(result[name], errors="raise").astype("int64")
        require(result[name].le(end).all(), "Beyond observed coverage")
    require((result[DATES[0]] < result[DATES[1]]).all(), "Invalid label maturity")
    return result
