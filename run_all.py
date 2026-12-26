import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PIPELINE_SCRIPTS = ["make_dataset.py", "classify.py", "evaluate.py"]

for script_name in PIPELINE_SCRIPTS:
    print(f"\n=== {script_name} ===", flush=True)
    subprocess.run([sys.executable, os.path.join("src", script_name)], cwd=PROJECT_ROOT, check=True)

print("\nDone. Open results/results.md for the numbers.")
