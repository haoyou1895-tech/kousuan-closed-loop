#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_fp.py —— 误检归因：模型到底把什么当成了题目？
=======================================================
这是第 4 项（进化与归因，30 分）的核心工具。

为什么需要它：

  "mAP 涨了 0.01" 这种话说明不了任何问题，也无法指导下一步。
  真正要回答的是：错在哪儿？下一轮该补什么数据？

  产品的说法是「模型不知道页面边界在哪」——
  但这只是一句假设。要变成结论，必须给出可量化的证据：

      有多少比例的误检，落在页面边缘（页眉/页脚/左右邻页）？

  如果这个比例很高 → 归因成立，下一轮补边界负样本。
  如果误检大部分在正文中间 → 归因错了，得换方向。

方法（不依赖人工判断，可复算）：
  1. 在锁定测试集上跑推理
  2. 每个预测框找 IoU 最大的未匹配 GT；IoU≥0.5 算命中，否则算误检
  3. 误检框按其中心点落在页面的哪个带分类：
       right_edge / left_edge   左右邻页露出
       top_band / bottom_band   页眉、页码、签字栏
       inner                    正文内部（真正的"看错了"）
  4. 同时统计漏检，并输出误检框的裁剪拼图供人工复核

用法：
    py src/analyze_fp.py --weights models/m0_v0/run/weights/best.pt --tag m0_v0
    py src/analyze_fp.py --weights models/m1_v1/run/weights/best.pt --tag m1_v1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

LOCKED = ROOT / "data/test_locked"
REPORTS = ROOT / "reports/fp_analysis"

# 页面分带阈值（归一化坐标）。取值依据：正文最外列的框中心 x 约 0.15 / 0.85，
# 因此把 0.88 / 0.12 作为边界不会误伤正文。
BAND = {"left": 0.12, "right": 0.88, "top": 0.15, "bottom": 0.85}


def xywh_to_xyxy(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(txt: Path):
    out = []
    if not txt.exists():
        return out
    for line in txt.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        out.append(xywh_to_xyxy(*map(float, p[1:5])))
    return out


def classify(box) -> str:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if cx > BAND["right"]:
        return "right_edge"
    if cx < BAND["left"]:
        return "left_edge"
    if cy < BAND["top"]:
        return "top_band"
    if cy > BAND["bottom"]:
        return "bottom_band"
    return "inner"


BAND_CN = {
    "right_edge": "右侧邻页露出",
    "left_edge": "左侧邻页露出",
    "top_band": "页眉 / 标题",
    "bottom_band": "页脚 / 页码 / 签字栏",
    "inner": "正文内部（真看错）",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou-th", type=float, default=0.5, help="匹配阈值，低于此算误检")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    ap.add_argument("--crops", type=int, default=24, help="导出多少个误检裁剪图")
    args = ap.parse_args()

    from PIL import Image, ImageDraw
    from ultralytics import YOLO

    REPORTS.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(ROOT / args.weights) if not Path(args.weights).is_absolute()
                 else args.weights)

    imgs = sorted((LOCKED / "images").glob("*.jpg"))
    print(f"锁定测试集 {len(imgs)} 张，权重 {args.tag}，conf={args.conf}")

    rows, crops = [], []
    band_cnt, det_band = Counter(), Counter()
    n_gt = n_tp = n_fp = n_fn = 0

    for img in imgs:
        gts = load_gt(LOCKED / "labels" / f"{img.stem}.txt")
        res = model.predict(str(img), conf=args.conf, imgsz=args.imgsz,
                            device=args.device, verbose=False)[0]
        preds = [tuple(map(float, b)) for b in res.boxes.xyxyn.cpu().numpy()]

        n_gt += len(gts)
        used = [False] * len(gts)
        for p in preds:
            best, best_iou = -1, 0.0
            for i, g in enumerate(gts):
                if used[i]:
                    continue
                v = iou(p, g)
                if v > best_iou:
                    best, best_iou = i, v
            if best >= 0 and best_iou >= args.iou_th:
                used[best] = True
                n_tp += 1
            else:
                n_fp += 1
                b = classify(p)
                band_cnt[b] += 1
                rows.append({"image": img.name, "band": b,
                             "x1": round(p[0], 4), "y1": round(p[1], 4),
                             "x2": round(p[2], 4), "y2": round(p[3], 4),
                             "best_iou": round(best_iou, 3)})
                if len(crops) < args.crops:
                    crops.append((img, p, b))
        n_fn += sum(1 for u in used if not u)

    # ---- 误检裁剪拼图：人工复核分类是否合理 ----
    if crops:
        tile_w, tile_h = 260, 90
        cols = 4
        rows_n = (len(crops) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile_w, rows_n * (tile_h + 18)), "white")
        d = ImageDraw.Draw(sheet)
        for k, (img, p, b) in enumerate(crops):
            im = Image.open(img).convert("RGB")
            W, H = im.size
            pad = 0.02
            box = (max(0, p[0] - pad) * W, max(0, p[1] - pad) * H,
                   min(1, p[2] + pad) * W, min(1, p[3] + pad) * H)
            c = im.crop(tuple(int(v) for v in box)).resize((tile_w, tile_h))
            cx, cy = (k % cols) * tile_w, (k // cols) * (tile_h + 18)
            sheet.paste(c, (cx, cy))
            d.text((cx + 3, cy + tile_h + 3), f"{b}", fill=(180, 0, 0))
        sheet.save(REPORTS / f"fp_crops_{args.tag}.jpg", quality=88)

    # ---- 落盘 ----
    with open(REPORTS / f"fp_detail_{args.tag}.csv", "w", encoding="utf-8-sig",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "band", "x1", "y1", "x2",
                                          "y2", "best_iou"])
        w.writeheader()
        w.writerows(rows)

    tot_fp = sum(band_cnt.values()) or 1
    summary = {
        "tag": args.tag, "weights": args.weights, "conf": args.conf,
        "n_images": len(imgs), "n_gt": n_gt, "n_tp": n_tp,
        "n_fp": n_fp, "n_fn": n_fn,
        "precision": round(n_tp / max(1, n_tp + n_fp), 4),
        "recall": round(n_tp / max(1, n_gt), 4),
        "fp_by_band": {BAND_CN[k]: v for k, v in band_cnt.most_common()},
        "fp_edge_share": round(
            sum(v for k, v in band_cnt.items() if k != "inner") / tot_fp, 4),
    }
    (REPORTS / f"summary_{args.tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 62)
    print(f"GT 框 {n_gt}   命中 {n_tp}   误检 {n_fp}   漏检 {n_fn}")
    print(f"精确率 {summary['precision']:.4f}   召回率 {summary['recall']:.4f}")
    print("-" * 62)
    print("误检落点分布：")
    for k, v in band_cnt.most_common():
        bar = "█" * max(1, round(v / tot_fp * 40))
        print(f"  {BAND_CN[k]:<18} {v:>4}  {v/tot_fp*100:5.1f}%  {bar}")
    print("-" * 62)
    print(f"边缘类误检占比：{summary['fp_edge_share']*100:.1f}%")
    print(f"（若显著高于 50%，说明「模型不知道页面边界」这一归因成立）")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
