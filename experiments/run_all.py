"""Run all six experiments in order: python run_all.py [path-to-CarND-LaneLines-P1]"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
for script in sorted(here.glob("0*.py")):
    print(f"\n=== {script.name}", flush=True)
    subprocess.run([sys.executable, str(script), *sys.argv[1:]], check=True)
