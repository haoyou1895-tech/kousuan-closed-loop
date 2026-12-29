"""One page in, one score out. Boxes use normalized xyxy coordinates."""
import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment


def normalize(text):
    if not isinstance(text, str):
        raise ValueError("Use a string, including an empty string for a failed prediction")
    value = "".join(unicodedata.normalize("NFKC", text).split())
    return value.replace("−", "-")


def boxes(rows):
    values = np.asarray([row["box"] for row in rows], dtype=float)
    if not rows:
        return np.empty((0, 4))
    if values.shape != (len(rows), 4) or not np.isfinite(values).all():
        raise ValueError("Invalid box shape or value")
    if (values < 0).any() or (values > 1).any() or (values[:, 2:] <= values[:, :2]).any():
        raise ValueError("Expected positive normalized xyxy boxes")
    return values


def score_page(truth, predictions):
    expected = [normalize(row["text"]) for row in truth]
    if any(not text for text in expected):
        raise ValueError("Incomplete reference transcription")
    actual = [normalize(row["text"]) for row in predictions]
    a, b = boxes(truth), boxes(predictions)
    start = np.maximum(a[:, None, :2], b[None, :, :2])
    end = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(end - start, 0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    iou = intersection / (area_a[:, None] + area_b[None, :] - intersection)
    # One extra valid match outweighs any change in the sum of IoUs.
    bonus = min(len(a), len(b)) + 1
    weights = np.where(iou >= 0.5, bonus + iou, 0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    matches = [(i, j) for i, j in zip(rows, cols) if weights[i, j] > 0]
    wrong = sum(expected[i] != actual[j] for i, j in matches)
    missed = len(a) - len(matches)
    extra = len(b) - len(matches)
    edits = missed + extra + wrong
    return dict(total=len(a), correct=len(matches) - wrong, missed=missed, extra=extra,
                wrong_text=wrong, edits=edits, detection_pass=not (missed or extra),
                full_pass=edits == 0)
