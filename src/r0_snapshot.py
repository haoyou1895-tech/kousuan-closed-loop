"""Save R0 input and output digests and check the held-out validation identities."""
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / f"models/r0_s{int(os.environ.get('R0_SEED', '42'))}"
EXP = ROOT.parent / "实验3/exp3_ocr_yolo"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    pages = json.loads((RUN / "dataset/manifest.json").read_text())
    assert len(pages) == len({p["source"]["group"] for p in pages}) == 48
    locked = json.loads((ROOT/"data/test_locked/hash_manifest.json").read_text(encoding="utf8"))
    assert not {p["source"]["sha256"] for p in pages} & {r["sha256"] for r in locked["entries"]}
    for p in pages:
        assert digest(ROOT / p["source"]["path"]) == p["source"]["sha256"]
    src = RUN / "source"
    src.mkdir(exist_ok=True)
    for name in ["phase5_paths", "r0_det", "r0_rec", "r0_features", "r0_eval", "r0_snapshot", "r0_diagnosis",
                 "phase2_metrics", "phase3_prepare", "phase3_rec_probe"]:
        shutil.copy2(ROOT/"src"/(name+".py"), src)
    files = [ROOT/"weights/yolov8n.pt", EXP/"pretrain_models/PP-OCRv5_mobile_rec_pretrained.pdparams",
             EXP/"third_party/PaddleOCR/ppocr/utils/dict/ppocrv5_dict.txt"]
    files.extend((ROOT/"reports/phase3").glob("*-versions.txt"))
    files.extend(p for p in (RUN/"dataset").rglob("*") if p.is_file() and p.suffix != ".cache")
    files.extend(src.glob("*.py"))
    for name in ("det/weights/best.pt", "det/results.csv", "det/args.yaml",
                 "rec/best.pdparams", "rec/history.json", "rec/diagnosis.json", "rec/predictions.json",
                 "boxes.json", "recognized.json", "scores.json"):
        files.append(RUN/name)
    checks = {str(p.relative_to(ROOT.parent)): digest(p) for p in files}
    (RUN/"snapshot.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf8")
    print("verified",len(checks),"files")


if __name__ == "__main__":
    main()

