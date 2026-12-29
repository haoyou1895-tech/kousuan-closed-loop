"""Export only the cold-start development split for local training checks."""
import csv
import hashlib
from pathlib import Path

from PIL import Image, ImageOps
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/phase2/repair_v1"
OUT = ROOT / "data/phase3_probe"


def read(name):
    with (SOURCE / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main():
    refs = read("reference_only.csv")
    for split, expected in [("train", 24), ("val", 6)]:
        pages = [r for r in read("allocation.csv") if r["role"] == "seed_" + split]
        assert len(pages) == expected
        for folder in ("images", "labels", "crops"):
            (OUT / folder / split).mkdir(exist_ok=True, parents=True)
        records = []
        for row in pages:
            src = ROOT / row["path"]
            assert hashlib.sha256(src.read_bytes()).hexdigest() == row["sha256"]
            with Image.open(src) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            image.save(OUT / "images" / split / (src.stem + ".jpg"), quality=96)
            labels = []
            for ref in refs:
                if ref["page"] != src.stem:
                    continue
                x, y, u, v = [float(ref[key]) for key in ("x1", "y1", "x2", "y2")]
                labels.append(f"0 {(x+u)/2:.8f} {(y+v)/2:.8f} {u-x:.8f} {v-y:.8f}")
                w, h = image.size
                crop = image.crop((round(x*w), round(y*h), round(u*w), round(v*h)))
                name = f"crops/{split}/{src.stem}_{ref['index']}.png"
                crop.save(OUT / name)
                records.append(f"{name}\t{ref['text']}")
            assert labels
            (OUT / "labels" / split / (src.stem + ".txt")).write_text(
                "\n".join(labels) + "\n", encoding="utf-8")
        (OUT / f"{split}.txt").write_text("\n".join(records) + "\n", encoding="utf-8")
        print(split, len(pages), len(records))
    config = dict(path=OUT.as_posix(), train="images/train", val="images/val", names=["formula_row"])
    (OUT / "data.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
