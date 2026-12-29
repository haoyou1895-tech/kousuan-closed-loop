"""Check GPU training, checkpoint reload and prediction on the development split."""
import json
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/phase3_probe"


def main():
    detector = YOLO(ROOT / "weights/yolov8n.pt")
    before = detector.model.model[0].conv.weight.detach().cpu().clone()
    detector.train(
        data=str(DATA / "data.yaml"), epochs=1, batch=2, imgsz=640,
        workers=0, device=0, project=str(ROOT / "models"), name="phase3_det_probe",
        seed=42, fliplr=0, mosaic=0, plots=False, amp=False, verbose=False,
    )
    out = Path(detector.trainer.save_dir)
    restored = YOLO(out / "weights/best.pt")
    current = restored.model.model[0].conv.weight.detach().cpu()
    delta = float((current - before.half().float()).abs().max())
    assert delta > 0 and torch.isfinite(current).all()
    page = sorted((DATA / "images/val").glob("*.jpg"))[0]
    result = restored.predict(str(page), device=0, imgsz=640, verbose=False)[0]
    report = dict(page=page.name, boxes=len(result.boxes), max_weight_change=delta,
                  reload_ok=True, gpu=torch.cuda.get_device_name(0))
    (out / "probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
