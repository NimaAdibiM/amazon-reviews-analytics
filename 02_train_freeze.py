"""PyCharm entry point. No parameters required."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"phase 2/output"

if __name__=="__main__":
    subprocess.run([sys.executable, ROOT/"training/run.py", 'train', '--source', SOURCE, '--workers', '2'],cwd=ROOT,check=True)
    print("PASS 02_train_freeze")
