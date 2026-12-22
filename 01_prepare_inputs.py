"""PyCharm entry point. No parameters required."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"phase 2/output"

if __name__=="__main__":
    if (ROOT/"preprocessing/evidence/complete.json").exists():
        if not (ROOT/"preprocessing/cache").exists():
            subprocess.run([sys.executable, ROOT/"preprocessing/rebuild_cache.py"],cwd=ROOT,check=True)
    else:
        subprocess.run([sys.executable, ROOT/"preprocessing/prepare_inputs.py"],cwd=ROOT,check=True)
    subprocess.run([sys.executable, ROOT/"evaluation/verify.py", '--source', SOURCE],cwd=ROOT,check=True)
    print("PASS 01_prepare_inputs")
