"""Parallel feature extraction for independent development pages."""
import argparse
import json
import os
from phase5_paths import run_path
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

model = None


def extract(job):
    global model
    from r0_rec import feature_page, pretrained, np
    page, rows, target = job
    if target.exists():
        return target.name
    if model is None:
        model = pretrained()
    data = feature_page(model, page, rows)
    temp = target.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("wb") as stream:
        np.save(stream, data)
    temp.replace(target)
    return target.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = run_path(Path(__file__).resolve().parents[1])
    pages = json.loads((root / "dataset/manifest.json").read_text())
    dest = root / ("pred_features" if args.predicted else "rec")
    dest.mkdir(exist_ok=True)
    if args.predicted:
        predicted = json.loads((root / "boxes.json").read_text())
        jobs = [(p, predicted[p["file"]], dest / (p["file"] + ".npy"))
                for p in pages if p["split"] == "val" and predicted[p["file"]]]
    else:
        jobs = [(p, p["truth"], dest / (p["file"] + ".npy")) for p in reversed(pages)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(extract, jobs):
            print(name, flush=True)
