import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit.layout_integrity import sha,verify_source

class LayoutIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.rel="training/run.py"
        self.record=json.loads((ROOT/"audit/layout_migration.json").read_text())["frozen_source"][self.rel]
        for relative in (self.rel,self.record["recorded_source"],"audit/layout_migration.json"):
            target=self.root/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/relative,target)

    def test_recorded_and_relocated_sources_match(self):
        verify_source(self.root,self.rel,self.record["original_sha256"])

    def test_modified_relocated_code_is_rejected(self):
        with (self.root/self.rel).open("ab") as f: f.write(b"\n")
        with self.assertRaises(ValueError):
            verify_source(self.root,self.rel,self.record["original_sha256"])

    def test_modified_recorded_code_is_rejected(self):
        with (self.root/self.record["recorded_source"]).open("ab") as f: f.write(b"\n")
        with self.assertRaises(ValueError):
            verify_source(self.root,self.rel,self.record["original_sha256"])

    def test_fresh_run_accepts_current_source_hash(self):
        verify_source(self.root,self.rel,sha(self.root/self.rel))
