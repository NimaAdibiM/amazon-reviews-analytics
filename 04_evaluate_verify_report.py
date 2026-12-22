"""PyCharm entry point. No parameters required."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"phase 2/output"

if __name__=="__main__":
    subprocess.run([sys.executable, ROOT/"evaluation/benchmark.py", '--source', SOURCE],cwd=ROOT,check=True)
    subprocess.run([sys.executable, ROOT/"evaluation/verify.py", '--source', SOURCE, '--full'],cwd=ROOT,check=True)
    subprocess.run([sys.executable, ROOT/"evaluation/report.py"],cwd=ROOT,check=True)
    print("PASS 04_evaluate_verify_report")
