"""Build a separate review snapshot from audited boxes and image readings."""
from collections import Counter
import hashlib
import unicodedata
from pathlib import Path
from itertools import combinations
import random
from phase2_split import clusters

from phase2_inventory import OUT, ROOT, read_rows, read_json, write_rows, page_content
from PIL import Image, ImageOps

REVIEW = OUT / "review35"
DEST = OUT / "repair_v1"
DROP = {
    "375": {0, 1, 2},  # Adjacent page.
    "541": {10, 11}, "267": {30}, "526": {36},  # Repeated boxes.
    "557": {45, 46, 47}, "493": {20}, "548": {9}, "399": {30},  # Stray marks.
}
# These two pages have partial source annotations but complete detector boxes.
USE_DETECTION = {"12", "170"}
UNCERTAIN = {"374": {10}, "406": {2}, "539": {4}, "441": {30}, "170": {23}}


def normalize(value):
    value = unicodedata.normalize("NFKC", value)
    return "".join(value.split()).translate(str.maketrans("×∗÷−", "**/-"))


def annotations():
    data = read_json(ROOT.parent / "实验3/实验3/origin/Label.json")
    result = {}
    for item in data:
        valid = [a for a in item["annotations"] if not a.get("was_cancelled")]
        if not valid:
            continue
        texts = []
        for box in valid[-1]["result"]:
            if "x" in box.get("value", {}):
                text = (box.get("meta") or {}).get("text") or [""]
                texts.append(text[0] if isinstance(text, list) else text)
        result[Path(item["data"]["image"]).stem] = texts
    return result


def review_rows():
    source = annotations()
    readings = {}
    for line in (REVIEW / "readings.txt").read_text(encoding="utf-8").splitlines():
        page, *values = line.split()
        readings[page] = values
    rows = []
    for name in ["label_records", "legacy_boxes"]:
        for row in read_rows(ROOT / "reports/audit_text" / (name + ".csv")):
            page = row["page"]
            if page not in selected or (page in USE_DETECTION) != (name == "legacy_boxes"):
                continue
            index = int(row["index"])
            if index in DROP.get(page, set()):
                continue
            text = "" if page in USE_DETECTION else source[page][index].strip()
            origin = "legacy_text" if text else "ai_visual"
            if not text:
                text = readings[page].pop(0)
            coords = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
            if page == "493" and index == 21:
                coords[0] = 0.637
            if page == "121" and index == 33:
                coords[0] = 0.022
            if page == "496" and index == 2:
                coords[3] += 0.013
            if page == "306" and index in (9, 10, 23):
                coords[2] = min(1, coords[2] + 0.012)
            x, y, right, bottom = coords
            assert 0 <= x < right <= 1 and 0 <= y < bottom <= 1
            rows.append(dict(page=page, index=index, box_source=name, origin=origin,
                             x1=x, y1=y, x2=right, y2=bottom, text=normalize(text),
                             review=int(index in UNCERTAIN.get(page, set()))))
    assert not any(readings.values())
    return rows


def overlap_check(rows):
    stems = page_content()
    for name in stems:
        stems[name] = {normalize(t) for t in stems[name]}
    for page in selected:
        stems[page + ".jpg"] = {r["text"].split("=")[0] for r in rows if r["page"] == page}
    matches = []
    for page in selected:
        name = page + ".jpg"
        for other, values in stems.items():
            if other not in allocation or allocation[other]["group"] == allocation[name]["group"]:
                continue
            common = len(stems[name] & values)
            if common >= max(8, .65 * min(len(stems[name]), len(values))):
                matches.append(dict(page=name, other=other, common=common,
                                    role=allocation[name]["role"], other_role=allocation[other]["role"]))
    write_rows(DEST / "overlap.csv", matches, ["page", "other", "common", "role", "other_role"])
    print("cross-group hits", len(matches))
    return stems


def allocate(stems, rows):
    pages = read_rows(OUT / "inventory.csv")
    pairs = read_rows(OUT / "pairs.csv")
    for a, b in combinations(pages, 2):
        x, y = stems[a["file"].lower()], stems[b["file"].lower()]
        if len(x & y) >= max(8, .65 * min(len(x), len(y))):
            pairs.append(dict(left=a["file"], right=b["file"]))
    groups = clusters(pages, pairs)
    blocked = {r["image_file"].lower() for r in read_rows(
        ROOT / "reports/audit_text/pages.csv") if r["flags"]}
    blocked -= {p + ".jpg" for p in selected}
    blocked.update({"252.jpg", "371.jpg", "559.jpg", "566.jpg"})
    # Preserve the original draw. Newly verified pages can fill unused groups.
    blocked.update(page + ".jpg" for page in UNCERTAIN)
    rng = random.Random(20261217)
    eligible = []
    for group, members in sorted(groups.items()):
        protected = any(r["source"] == "locked" for r in members)
        options = []
        for r in members:
            r["group"] = group
            r["role"] = "sibling"
            if protected:
                r["role"] = "legacy_test" if r["source"] == "locked" else "protected"
            elif r["file"].lower() in blocked:
                r["role"] = "hold"
            else:
                options.append(r)
        if options:
            eligible.append(rng.choice(options))
    if len(eligible) < 96:
        raise ValueError("Insufficient groups")
    rng.shuffle(eligible)
    for r in eligible[96:]:
        r["role"] = "reserve"
    ordered = sorted(eligible[:96], key=lambda r: float(r["sharpness"]))
    for start in range(0, 96, 32):
        block = sorted(ordered[start:start + 32], key=lambda r: float(r["brightness"]))
        for offset in (0, 16):
            batch = block[offset:offset + 16]
            rng.shuffle(batch)
            roles = (["seed_train"] * 4 + ["seed_val"] + ["extra_val"] * 3
                     + ["pool1"] * 3 + ["pool2"] * 3 + ["pool3"] * 3)
            roles.remove(f"pool{1 + start // 32}")
            for r, role in zip(batch, roles, strict=True):
                r["role"] = role
    pending = {r["page"] for r in rows if r["review"]}
    occupied = {r["group"] for r in pages if r["role"] != "hold"}
    for r in pages:
        page = Path(r["file"]).stem
        if r["role"] == "hold" and page in UNCERTAIN and page not in pending:
            r["role"] = "sibling" if r["group"] in occupied else "reserve"
            occupied.add(r["group"])
        r["label_source"] = "repair_v1" if page in selected else "legacy"
    write_rows(DEST / "allocation.csv", pages, list(pages[0]))
    print(Counter(r["role"] for r in pages))
    return pages


def build_reference(pages, rows):
    roles = {"seed_train", "seed_val", "extra_val", "pool1", "pool2", "pool3"}
    active = {Path(r["file"]).stem: r for r in pages if r["role"] in roles}
    assert len(active) == len({r["group"] for r in active.values()}) == 96
    source = annotations()
    reference = [r for r in rows if r["page"] in active]
    for raw in read_rows(ROOT / "reports/audit_text/label_records.csv"):
        p = raw["page"]
        if p not in active or p in selected:
            continue
        i = int(raw["index"])
        reference.append(dict(page=p, index=i, box_source="label_records",
                              origin="legacy_text", x1=float(raw["x1"]), y1=float(raw["y1"]),
                              x2=float(raw["x2"]), y2=float(raw["y2"]),
                              text=normalize(source[p][i]), review=0))
    assert {r["page"] for r in reference} == set(active)
    assert len({(r["page"], r["index"]) for r in reference}) == len(reference)
    for r in reference:
        assert r["text"] and not r["review"]
        assert 0 <= r["x1"] < r["x2"] <= 1 and 0 <= r["y1"] < r["y2"] <= 1
    write_rows(DEST / "reference_only.csv", reference, list(reference[0]))
    print("reference", len(reference), Counter(r["origin"] for r in reference))


def main():
    rows = review_rows()
    confirmed = {(r["page"], int(r["index"]), r["text"])
                 for r in read_rows(REVIEW / "confirmed.csv")}
    for row in rows:
        key = (row["page"], row["index"], row["text"])
        if row["review"] and key in confirmed:
            row.update(review=0, origin="ai_visual_user_verified")
            confirmed.remove(key)
    if confirmed:
        raise ValueError("Confirmation no longer matches the source transcription")
    counts = Counter(r["page"] for r in rows)
    assert set(counts) == selected and set(counts.values()) <= {30, 45}
    assert len({(r["page"], r["index"]) for r in rows}) == len(rows)
    assert all(r["text"] for r in rows)
    for page in selected:
        info = allocation[page + ".jpg"]
        image = ROOT / info["path"]
        assert hashlib.sha256(image.read_bytes()).hexdigest() == info["sha256"]
        with Image.open(image) as original:
            upright = ImageOps.exif_transpose(original)
            assert upright.height > upright.width
    write_rows(DEST / "annotations.csv", rows, list(rows[0]))
    write_rows(DEST / "uncertain.csv", [r for r in rows if r["review"]], list(rows[0]))
    pages = allocate(overlap_check(rows), rows)
    build_reference(pages, rows)
    print(len(counts), len(rows), Counter(r["origin"] for r in rows))


if __name__ == "__main__":
    allocation = {r["file"].lower(): r for r in read_rows(OUT / "allocation.csv")}
    selected = {Path(r["file"]).stem for r in read_rows(OUT / "annotation_review.csv")}
    main()
