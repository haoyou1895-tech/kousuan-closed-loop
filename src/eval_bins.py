#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_bins.py —— 把测试集按成像条件拆档，看模型到底在哪一档崩
============================================================
为什么必须拆档：

  整体 mAP 0.98 这个数字会骗人。它是 58 张图的平均，
  如果 40 张清晰图都是 0.999、18 张糊图只有 0.85，平均下来仍然好看，
  但真实用户拍糊的那一次，体验就是崩的。

  产品经理看指标的第一动作永远是「拆」：拆人群、拆场景、拆设备。
  不拆开的平均数，等于把最差的那批用户藏在里面。

本脚本算三件事（都按档分组）：
  1. 检出率 recall   —— 该找到的题，找到了几成
  2. 准确率 precision —— 找到的框，有多少是对的
  3. 定位质量 meanIoU —— 框得准不准（这是 mAP@0.5:0.95 上不去的直接原因）

用法：
    py src/eval_bins.py --weights models/m0_v0/run/weights/best.pt --tag m0_v0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOCKED = ROOT / "data/test_locked"


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4) b: (M,4)，格式 x1y1x2y2，返回 (N,M) 的 IoU。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def load_gt(txt: Path, w: int, h: int) -> np.ndarray:
    rows = []
    if txt.exists():
        for line in txt.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cx, cy, bw, bh = (float(x) for x in p[1:5])
            rows.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                         (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(rows, dtype=float)


def bin_of(sharp: float, bright: float) -> tuple[str, str]:
    s = "blur" if sharp < 150 else ("mid" if sharp <= 1000 else "sharp")
    b = "dark" if bright < 140 else ("normal" if bright <= 195 else "bright")
    return s, b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    man = json.loads((LOCKED / "hash_manifest.json").read_text(encoding="utf-8"))
    meta = {e["file"]: e for e in man["entries"]}

    model = YOLO(str(ROOT / args.weights))

    rows = []
    for p in sorted((LOCKED / "images").iterdir()):
        e = meta.get(p.name, {})
        w, h = int(e.get("width", 0)), int(e.get("height", 0))
        gt = load_gt(LOCKED / "labels" / (p.stem + ".txt"), w, h)
        r = model.predict(str(p), imgsz=args.imgsz, conf=args.conf,
                          device=args.device, verbose=False)[0]
        if len(gt) == 0:
            continue
        if r.boxes is None or len(r.boxes) == 0:
            rows.append((p.name, e, 0, 0, 0.0, len(gt)))
            continue
        bx = r.boxes.xyxy.cpu().numpy()
        iou = iou_matrix(bx, gt)
        # 贪心匹配：每个预测框认领一个 IoU 最高的未占用真值
        order = np.argsort(-iou.max(axis=1))
        used = set()
        tp = 0
        ious = []
        for i in order:
            j = int(iou[i].argmax())
            if iou[i, j] >= 0.5 and j not in used:
                used.add(j)
                tp += 1
                ious.append(float(iou[i, j]))
        rows.append((p.name, e, tp, len(bx), float(np.mean(ious)) if ious else 0.0, len(gt)))

    # ---- 按档汇总 ----
    groups: dict[str, list] = {}
    for name, e, tp, npred, miou, ngt in rows:
        s, b = bin_of(e.get("sharpness", 0), e.get("brightness", 0))
        for key in (s, "亮度:" + b, "全部"):
            groups.setdefault(key, []).append((tp, npred, miou, ngt))

    print(f"\n{'='*74}")
    print(f"  {args.tag} 在 {len(rows)} 张封存测试图上的分档表现（IoU≥0.5 计为命中）")
    print(f"{'='*74}")
    print(f"  {'分档':<14}{'图数':>5}{'真值框':>8}{'检出率':>9}{'准确率':>9}{'平均IoU':>9}")
    print(f"  {'-'*70}")
    out_rows = []
    for key in ["全部", "sharp", "mid", "blur", "亮度:dark", "亮度:normal", "亮度:bright"]:
        g = groups.get(key)
        if not g:
            continue
        tp = sum(x[0] for x in g)
        npred = sum(x[1] for x in g)
        ngt = sum(x[3] for x in g)
        rec = tp / ngt if ngt else 0
        prec = tp / npred if npred else 0
        miou = float(np.mean([x[2] for x in g if x[2] > 0])) if any(x[2] > 0 for x in g) else 0
        print(f"  {key:<14}{len(g):>5}{ngt:>8}{rec:>9.3f}{prec:>9.3f}{miou:>9.3f}")
        out_rows.append({"bin": key, "n_images": len(g), "n_gt": ngt,
                         "recall": round(rec, 4), "precision": round(prec, 4),
                         "mean_iou": round(miou, 4)})

    out = ROOT / "reports" / f"bins_{args.tag}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(out_rows)
    print(f"\n已存 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
