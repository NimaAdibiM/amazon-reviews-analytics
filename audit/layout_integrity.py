import hashlib
import json
from pathlib import Path

def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verify_source(root, relative, expected):
    root = Path(root)
    current = root / relative
    if sha(current) == expected:
        return
    records = json.loads((root / "audit/layout_migration.json").read_text(encoding="utf-8"))
    rec = records["frozen_source"][relative]
    original = root / rec["recorded_source"]
    if not (rec["original_sha256"] == expected == sha(original)
            and rec["relocated_sha256"] == sha(current)):
        raise ValueError(f"Code identity or layout migration mismatch: {relative}")
