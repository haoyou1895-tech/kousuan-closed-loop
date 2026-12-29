"""Diagnose errors on fixed reference crops to isolate recognition mistakes."""
from collections import Counter
import json
import os
from pathlib import Path

run = Path(__file__).resolve().parents[1]/f"models/r0_s{int(os.environ.get('R0_SEED', '42'))}"
pages = json.loads((run/"dataset/manifest.json").read_text())
predictions = json.loads((run/"rec/predictions.json").read_text())
truth = [row["text"] for page in pages if page["split"] == "val" for row in page["truth"]]
counts = Counter()
for expected, actual in zip(truth, predictions, strict=True):
    if expected == actual:
        counts["exact"] += 1
    elif expected.count("=") != 1 or actual.count("=") != 1:
        counts["ambiguous_separator"] += 1
    else:
        question, answer = expected.split("=")
        left, right = actual.split("=")
        if question == left:
            counts["answer_only"] += 1
        elif answer == right:
            counts["question_only"] += 1
        else:
            counts["both"] += 1
print(counts)
(run/"rec/diagnosis.json").write_text(json.dumps(counts, indent=2))

