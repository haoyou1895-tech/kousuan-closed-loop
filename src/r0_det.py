"""Prepare and train the paired development detector."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"
from PIL import Image, ImageOps
from phase3_prepare import ROOT, read
import yaml

RUN = ROOT / f"models/r0_s{int(os.environ.get('R0_SEED', '42'))}"
DATA = RUN / "dataset"


def prepare():
    DATA.mkdir(parents=True, exist_ok=False)
    refs = read("reference_only.csv")
    manifest = []
    groups = set()
    for split, roles in [("train", {"seed_train"}), ("val", {"seed_val", "extra_val"})]:
        for folder in ("images", "labels"):
            (DATA / folder / split).mkdir(parents=True)
        for page in read("allocation.csv"):
            if page["role"] not in roles:
                continue
            assert page["group"] not in groups and page["legacy"] != "test"
            groups.add(page["group"])
            src = ROOT / page["path"]
            assert hashlib.sha256(src.read_bytes()).hexdigest() == page["sha256"]
            with Image.open(src) as original:
                im = ImageOps.exif_transpose(original).convert("RGB")
            name = src.stem + ".jpg"
            im.save(DATA / "images" / split / name, quality=96)
            rows = []
            labels = []
            for r in refs:
                if r["page"] != src.stem:
                    continue
                assert r["review"] == "0" and r["text"]
                x, y, u, v = [float(r[k]) for k in ("x1","y1","x2","y2")]
                labels.append(f"0 {(x+u)/2:.8f} {(y+v)/2:.8f} {u-x:.8f} {v-y:.8f}")
                rows.append(dict(box=[x,y,u,v], text=r["text"], origin=r["origin"]))
            assert rows
            (DATA / "labels" / split / (src.stem+".txt")).write_text("\n".join(labels)+"\n")
            manifest.append(dict(file=name, split=split, source=page, truth=rows))
        subset = [p for p in manifest if p["split"] == split]
        assert len(subset) == 24
        print(split, len(subset), sum(len(p["truth"]) for p in subset), flush=True)
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    cfg = dict(path=DATA.as_posix(), train="images/train", val="images/val", names=["formula_row"])
    (DATA / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from ultralytics import YOLO
    if args.resume:
        YOLO(RUN / "det/weights/last.pt").train(resume=True)
    else:
        prepare()
        YOLO(ROOT / "weights/yolov8n.pt").train(
            data=str(DATA/"data.yaml"), project=str(RUN), name="det", epochs=80,
            imgsz=1280, batch=2, device=0, workers=0, seed=int(os.environ.get("R0_SEED", "42")), amp=False,
            fliplr=0, flipud=0, degrees=8, scale=0.4, mosaic=1, close_mosaic=10,
            optimizer="AdamW", lr0=0.001, plots=False, verbose=False)
