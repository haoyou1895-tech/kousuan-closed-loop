"""Re-score fixed R0 predictions against a separate visual review overlay."""
import csv
import json
from collections import Counter
from pathlib import Path

from phase2_metrics import score_page

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "models/r0_s42"
OUT = ROOT / "reports/r0_review"


def load(name):
    return json.loads((RUN / name).read_text(encoding="utf8"))


def main():
    pages = [p for p in load("dataset/manifest.json") if p["split"] == "val"]
    predictions = load("rec/predictions.json")
    pipeline = load("recognized.json")
    with (OUT / "decisions.csv").open(encoding="utf8") as stream:
        decisions = {(r["file"], int(r["index"])):r for r in csv.DictReader(stream)}
    rows = []
    totals = Counter()
    for page in pages:
        name = page["file"]
        for i, item in enumerate(page["truth"]):
            old = item["text"]
            pred = predictions[len(rows)]
            decision = decisions.pop((name,i), None)
            if decision:
                assert old == decision["original"] and item["box"] == json.loads(decision["box"])
                item["text"] = decision["suggested"] or old
            new = item["text"]
            status = "agree_unchecked"
            if pred != old:
                status = "model"
                if decision and not decision["suggested"]:
                    status = "unclear"
                elif new != old:
                    status = "label" if new == pred else "both"
            a, b = new.partition("=")[2], pred.partition("=")[2]
            dot = (status == "model" and new.partition("=")[0] == pred.partition("=")[0]
                   and "." in a and a.replace(".", "") == b)
            rows.append(dict(file=name, index=i, original=old, predicted=pred, reviewed=new,
                             status=status, answer_dot_omitted=dot))
        totals.update(score_page(page["truth"], pipeline[name]))
    assert len(rows) == len(predictions) == 957 and not decisions
    with (OUT/"review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    answer = [r for r in rows if r["original"].count("=") == r["predicted"].count("=") == 1
              and r["original"].split("=")[0] == r["predicted"].split("=")[0]
              and r["original"] != r["predicted"]]
    summary = dict(answer_only=Counter(r["status"] for r in answer),
                   all_rows=Counter(r["status"] for r in rows),
                   missing_answer_dot=sum(r["answer_dot_omitted"] for r in rows),
                   reference_correct=sum(r["reviewed"] == r["predicted"] for r in rows),
                   pipeline=totals)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
