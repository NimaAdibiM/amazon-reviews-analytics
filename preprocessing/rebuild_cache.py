"""Rebuild omitted cache without overwriting the archived preparation evidence."""
import importlib.util
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_inputs", ROOT / "preprocessing/prepare_inputs.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)

if __name__ == "__main__":
    step = ROOT / "preprocessing"
    original = step / "evidence"
    cache = step / "cache"
    if cache.exists():
        raise SystemExit("Cache already exists; verify with 01_prepare_inputs.py. No change made.")
    with tempfile.TemporaryDirectory(prefix="rebuild-", dir=step) as temp:
        stage = Path(temp)
        recorded = json.loads((original / "complete.json").read_text(encoding="utf-8"))["sources"]["prepare_code"]
        prep.run(out=stage,recorded_prepare_code=recorded)
        expected_files = sorted(p.relative_to(original) for p in original.rglob("*.json"))
        rebuilt_files = sorted(p.relative_to(stage/"evidence") for p in (stage/"evidence").rglob("*.json"))
        if expected_files != rebuilt_files:
            raise RuntimeError("Rebuilt evidence inventory differs; original files unchanged.")
        for rel in expected_files:
            if prep.digest(original / rel) != prep.digest(stage / "evidence" / rel):
                raise RuntimeError(f"Rebuilt evidence differs: {rel}. Original files unchanged.")
        os.replace(stage / "cache", cache)
    print("PASS: exact archived preparation evidence matched; cache installed.")
