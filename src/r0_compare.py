"""Replay the same two validation label versions for all three R0 runs."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from phase2_metrics import score_page

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/r0_review"


def compare(seed, run=None):
    run = run or ROOT / f"models/r0_s{seed}"
    pages = json.loads((run / "dataset/manifest.json").read_text())
    output = json.loads((run / "recognized.json").read_text())
    rec = iter(json.loads((run / "rec/predictions.json").read_text()))
    with (OUT / "review.csv").open(encoding="utf-8-sig") as f:
        review = {(r["file"], int(r["index"])): r for r in csv.DictReader(f)}
    details = []
    for page in pages:
        if page["split"] != "val":
            continue
        name = page["file"]
        truth = page["truth"]
        revised = []
        preds = []
        for i, row in enumerate(truth):
            record = review.pop((name, i))
            assert record["original"] == row["text"]
            revised.append(dict(row, text=record["reviewed"]))
            preds.append(next(rec))
        for version, labels in [("original", truth), ("reviewed", revised)]:
            correct = sum(r["text"] == pred for r, pred in zip(labels, preds, strict=True))
            details.append(dict(seed=seed, file=name, version=version, crop_correct=correct,
                                **score_page(labels, output[name])))
    assert not review and next(rec, None) is None
    baseline = json.loads((run/"scores.json").read_text())["totals"]
    assert sum(r["edits"] for r in details if r["version"]=="original") == baseline["edits"]
    return details


def save(name, rows):
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    details, summary = [], []
    for seed in (42,43,44):
        records = compare(seed)
        details.extend(records)
        for version in ("original","reviewed"):
            subset = [r for r in records if r["version"] == version]
            assert len(subset) == 24
            keys = ["total","crop_correct","correct","missed","extra","wrong_text","edits",
                    "detection_pass","full_pass"]
            counts = {key:sum(r[key] for r in subset) for key in keys}
            assert counts["total"] == 957
            summary.append(dict(seed=seed, version=version, **counts,
                                accuracy=counts["correct"]/957, edits_per_page=counts["edits"]/24))
    save("three_seeds.csv", summary)
    save("three_seeds_pages.csv", details)
    for key in ("accuracy","edits_per_page"):
        values = [r[key] for r in summary if r["version"] == "reviewed"]
        print(key, mean(values), stdev(values))


if __name__ == "__main__":
    main()
