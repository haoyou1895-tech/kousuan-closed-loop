"""Reuse identical frozen reference features, never another detector's predictions."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models/r0_s42"


def execute(python, script, *args):
    subprocess.run([python, ROOT / "src" / script, *args], check=True)


def repeat(seed):
    os.environ["R0_SEED"] = str(seed)
    run = ROOT / f"models/r0_s{seed}"
    rec = ROOT / ".venv-rec/Scripts/python.exe"
    deadline = time.monotonic() + 1800
    while not (run / "boxes.json").exists():
        if time.monotonic() > deadline:
            raise TimeoutError(run)
        time.sleep(5)
    if (run / "dataset/manifest.json").read_bytes() != (BASE / "dataset/manifest.json").read_bytes():
        raise ValueError("Different reference pages")
    (run / "rec").mkdir(exist_ok=True)
    for cache in (BASE / "rec").glob("*.npy"):
        shutil.copyfile(cache, run / "rec" / cache.name)
    execute(rec, "r0_rec.py")
    execute(rec, "r0_features.py", "--predicted", "--workers", "4")
    execute(rec, "r0_eval.py", "rec")
    execute(sys.executable, "r0_eval.py", "score")
    execute(sys.executable, "r0_diagnosis.py")
    execute(sys.executable, "r0_snapshot.py")


if __name__ == "__main__":
    for number in sys.argv[1:]:
        repeat(int(number))
