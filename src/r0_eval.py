"""Run with det, rec and score in their respective Python environments."""
import argparse
import csv
import json
import os
from phase5_paths import run_path
import time
from pathlib import Path

RUN = run_path(Path(__file__).resolve().parents[1])
DATA = RUN / "dataset"
PAGES = [p for p in json.loads((DATA / "manifest.json").read_text()) if p["split"] == "val"]


def write(name, value):
    (RUN / name).write_text(json.dumps(value, indent=2), encoding="utf8")


def detect():
    from ultralytics import YOLO
    model = YOLO(RUN / "det/weights/best.pt")
    output = {}
    for page in PAGES:
        result = model.predict(str(DATA/"images/val"/page["file"]), imgsz=1280,
                               conf=0.35, iou=0.7, device=0, verbose=False)[0]
        output[page["file"]] = [dict(box=box, confidence=score) for box, score in
                                zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist())]
    write("boxes.json", output)
    print("proposals", sum(map(len,output.values())))


def recognize():
    from r0_rec import paddle, np, decode
    from phase3_rec_probe import Recognizer
    model = Recognizer()
    model.set_state_dict(paddle.load(str(RUN/"rec/best.pdparams")))
    model.eval()
    output = json.loads((RUN/"boxes.json").read_text())
    for name, rows in output.items():
        if rows:
            feats = np.load(RUN/"pred_features"/(name+".npy"))
            for row, text in zip(rows, decode(model.head.ctc_head, feats), strict=True):
                row["text"] = text
    write("recognized.json", output)


def score():
    from phase2_metrics import score_page
    output = json.loads((RUN/"recognized.json").read_text())
    rates = []
    for page in PAGES:
        name = page["file"]
        rates.append(dict(file=name, **score_page(page["truth"], output[name])))
    totals = {k:sum(row[k] for row in rates) for k in rates[0] if k != "file"}
    totals["pages"] = len(rates)
    totals["edits_per_page"] = totals["edits"]/len(rates)
    totals["line_accuracy"] = totals["correct"]/totals["total"]
    assert totals["total"] == totals["correct"] + totals["wrong_text"] + totals["missed"]
    write("scores.json", dict(totals=totals, details=rates))
    print(totals)


if __name__ == "__main__":
    operations = {"det": detect, "rec": recognize, "score": score}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=operations)
    operations[parser.parse_args().stage]()
