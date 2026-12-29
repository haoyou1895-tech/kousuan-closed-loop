"""Replay four detector proposals through the isolated PaddleOCR recognizer."""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase3"
OUT.mkdir(exist_ok=True, parents=True)


def detect(checkpoint):
    from ultralytics import YOLO

    page = sorted((ROOT / "data/phase3_probe/images/val").glob("*.jpg"))[0]
    prediction = YOLO(checkpoint).predict(str(page), imgsz=640, device=0, verbose=False)[0]
    crops = []
    with Image.open(page) as image:
        for box in prediction.boxes.xyxy.tolist():
            coords = list(map(round, box))
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            name = f"proposal_{len(crops)}.png"
            image.crop(coords).save(OUT / name)
            crops.append(dict(page=page.name, box=coords, file=name))
            if len(crops) == 4:
                break
    assert crops
    (OUT / "proposals.json").write_text(json.dumps(crops), encoding="utf8")


def recognize():
    from phase3_rec_probe import Recognizer, VOCAB, paddle, np, OUT as weights

    model = Recognizer()
    model.set_state_dict(paddle.load(str(weights / "probe.pdparams")))
    model.eval()
    crops = json.loads((OUT / "proposals.json").read_text(encoding="utf8"))
    for row in crops:
        with Image.open(OUT / row["file"]) as im:
            width = max(1, min(320, round(48 * im.width / im.height)))
            batch = np.zeros((1, 48, 320, 3), dtype="float32")
            batch[0, :, :width] = np.asarray(im.resize((width, 48)))[:, :, ::-1] / 127.5 - 1
        with paddle.no_grad():
            scores = model(paddle.to_tensor(batch.transpose(0, 3, 1, 2))).numpy()
        assert np.isfinite(scores).all()
        ids = scores[0].argmax(axis=1)
        row["text"] = "".join(VOCAB[k-1] for i, k in enumerate(ids) if k and (i == 0 or ids[i-1] != k))
    (OUT / "pipeline.json").write_text(json.dumps(crops, indent=2), encoding="utf8")
    print([r["text"] for r in crops])


if __name__ == "__main__":
    if sys.argv[1] == "recognize":
        recognize()
    else:
        detect(sys.argv[1])
        subprocess.run([ROOT / ".venv-rec/Scripts/python.exe", __file__, "recognize"], check=True)
