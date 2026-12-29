"""Build the formal study inventory without exposing transcripts to selection."""
import csv
import hashlib
import itertools
import json
import unicodedata
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "reports/phase2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def page_content():
    # Only compare question stems for duplicate screening. Discard answers.
    pages = {}
    for item in read_json(ROOT.parent / "实验3/实验3/origin/Label.json"):
        name = Path(item["data"]["image"]).name.lower()
        annotations = [a for a in item["annotations"] if not a.get("was_cancelled")]
        stems = set()
        for box in annotations[-1]["result"] if annotations else []:
            text = (box.get("meta") or {}).get("text") or [""]
            text = text[0] if isinstance(text, list) else text
            stem = unicodedata.normalize("NFKC", text).split("=")[0]
            stem = "".join(stem.split())
            if len(stem) >= 3:
                stems.add(stem)
        pages[name] = stems
    return pages


def inventory():
    origins = {}
    for folder, manifest, field in [
        ("coldstart", "manifest_coldstart.csv", "src_file"),
        ("timing", "manifest_timing.csv", "origin"),
        ("b100", "manifest.csv", "source_file"),
        ("active", "manifest.csv", "source_file"),
    ]:
        for row in read_rows(DATA / folder / manifest):
            key = Path(row[field]).name.lower()
            if key in origins:
                raise ValueError(f"Overlapping sources: {key}")
            origins[key] = folder
    locked = {e["sha256"] for e in read_json(DATA / "test_locked/hash_manifest.json")["entries"]}
    scanned = {r["file"].lower() for r in read_rows(ROOT / "reports/active_scan.csv")}
    pages = []
    for name, item in sorted(read_json(DATA / "manifest_source.json")["items"].items()):
        path = DATA / "raw" / item["file"]
        buf = path.read_bytes()
        digest = hashlib.sha256(buf).hexdigest()
        if digest != item["sha256"] or (digest in locked) != (item["exp3_split"] == "test"):
            raise ValueError(name)
        gray = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        coeff = cv2.dct(thumb.astype(np.float32))[:8, :8].flatten()[1:]
        phash = int(np.packbits(coeff > np.median(coeff)).tobytes().hex(), 16)
        width = round(600 * gray.shape[1] / gray.shape[0])
        scaled = cv2.resize(gray, (width, 600), interpolation=cv2.INTER_AREA)
        source = "locked" if digest in locked else origins.get(name.lower(), "unused")
        pages.append(dict(file=name, path=path.relative_to(ROOT).as_posix(), sha256=digest,
                          legacy=item["exp3_split"], source=source,
                          scanned=int(name.lower() in scanned), phash=f"{phash:016x}",
                          brightness=round(float(scaled.mean()), 2),
                          sharpness=round(float(cv2.Laplacian(scaled, cv2.CV_64F).var()), 2)))
    return pages


def main():
    pages = inventory()
    content = page_content()
    pairs = []
    for left, right in itertools.combinations(pages, 2):
        a, b = left["file"], right["file"]
        x, y = content[a.lower()], content[b.lower()]
        common = len(x & y)
        fraction = common / max(1, min(len(x), len(y)))
        distance = (int(left["phash"], 16) ^ int(right["phash"], 16)).bit_count()
        if distance <= 6 or (common >= 8 and fraction >= 0.65):
            pairs.append(dict(left=a, right=b, distance=distance, common=common,
                              overlap=round(fraction, 4)))
    write_rows(OUT / "inventory.csv", pages, list(pages[0]))
    write_rows(OUT / "pairs.csv", pairs, ["left", "right", "distance", "common", "overlap"])
    print(len(pages), "pages,", len(pairs), "pairs for review")


if __name__ == "__main__":
    main()
