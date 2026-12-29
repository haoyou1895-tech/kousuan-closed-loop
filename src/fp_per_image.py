#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fp_per_image.py —— 误检的按图分布
=================================
用途：判断「边缘误检占比很高」这件事，是全局问题还是局部问题。

为什么必须看这个
    汇总比率会骗人。假设 58 张图里有 150 个误检，其中 84% 在边缘：
      · 情形 A：58 张里 50 张都有边缘误检（平均 2.5 个/张）
        → 全局问题。每张图用户都得检查边缘，省事的效果没了。
      · 情形 B：58 张里只有 8 张有边缘误检（平均 16 个/张）
        → 局部问题。90% 的图一次通过，剩下 10% 是「拍摄时带到了邻页」
          这一类特定拍法造成的。
    两种情形的应对完全不同：
      A 要改模型（加边界先验、改损失）；
      B 要改输入（预处理裁边，把邻页裁掉），模型不用动。

    所以比率不能直接拿来当上线门禁，必须换成「有问题的图片占比」。

用法：
    py src/fp_per_image.py --weights models/m2_v2_s43/run/weights/best.pt --tag m2_v2_s43
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LOCKED = ROOT / "data/test_locked"
OUT = ROOT / "reports/fp_analysis"
BAND = {"left": 0.12, "right": 0.88, "top": 0.15, "bottom": 0.85}


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = ((a[2] - a[0]) * (a[3] - a[1])
          + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def band_of(box) -> str:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if cx > BAND["right"]:
        return "right"
    if cx < BAND["left"]:
        return "left"
    if cy < BAND["top"]:
        return "top"
    if cy > BAND["bottom"]:
        return "bottom"
    return "inner"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--iou-hit", type=float, default=0.5)
    args = ap.parse_args()

    from ultralytics import YOLO

    imgs = sorted((LOCKED / "images").glob("*.jpg"))
    if not imgs:
        print("[X] 锁定测试集为空")
        return 1
    model = YOLO(args.weights)

    rows, per_img = [], []
    for p in imgs:
        gts = []
        lp = LOCKED / "labels" / f"{p.stem}.txt"
        for line in lp.read_text().splitlines():
            s = line.split()
            if len(s) < 5:
                continue
            cx, cy, w, h = map(float, s[1:5])
            gts.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))

        res = model(str(p), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        preds = [tuple(b) for b in res.boxes.xyxyn.tolist()]

        # 一对一贪心配对：每个预测框只能吃掉一个 GT，避免「两个预测框
        # 抢同一个 GT 时都算命中」这种虚高。
        matched_pred = set()
        used2 = set()
        for i, pb in enumerate(preds):
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j in used2:
                    continue
                v = iou(pb, g)
                if v > best:
                    best, bj = v, j
            if best >= args.iou_hit:
                used2.add(bj)
                matched_pred.add(i)
        fps = [preds[i] for i in range(len(preds)) if i not in matched_pred]
        edge_fps = [b for b in fps if band_of(b) != "inner"]

        per_img.append({
            "file": p.name, "gt": len(gts), "pred": len(preds),
            "hit": len(matched_pred), "fp": len(fps), "fp_edge": len(edge_fps),
            "miss": len(gts) - len(matched_pred),
        })

    n = len(per_img)
    tot_fp = sum(r["fp"] for r in per_img)
    tot_edge = sum(r["fp_edge"] for r in per_img)
    imgs_with_edge = [r for r in per_img if r["fp_edge"] > 0]
    imgs_clean = [r for r in per_img if r["fp"] == 0]
    imgs_edge_only = [r for r in per_img if r["fp"] > 0 and r["fp"] == r["fp_edge"]]

    print(f"模型 {args.tag}  锁定测试集 {n} 张  conf={args.conf}")
    print("=" * 66)
    print(f"  误检总数            {tot_fp}")
    print(f"  其中边缘            {tot_edge} ({tot_edge/tot_fp:.1%})")
    print(f"  零误检的图           {len(imgs_clean)} / {n} ({len(imgs_clean)/n:.1%})")
    print(f"  有边缘误检的图        {len(imgs_with_edge)} / {n} "
          f"({len(imgs_with_edge)/n:.1%})")
    print(f"  误检全部在边缘的图     {len(imgs_edge_only)} / {n} "
          f"({len(imgs_edge_only)/n:.1%})")
    if imgs_with_edge:
        dense = sorted(imgs_with_edge, key=lambda r: -r["fp_edge"])
        print("\n  边缘误检最集中的 8 张：")
        for r in dense[:8]:
            print(f"    {r['file']:<16} GT {r['gt']:>3}  "
                  f"边缘误检 {r['fp_edge']:>3}  正文误检 {r['fp']-r['fp_edge']:>2}")
        head = sum(r["fp_edge"] for r in dense[: max(1, n // 10)])
        print(f"\n  最密的 10% 图片（{max(1, n//10)} 张）贡献了 "
              f"{head}/{tot_edge} = {head/max(1,tot_edge):.1%} 的边缘误检")

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f"per_image_{args.tag}.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_img[0]))
        w.writeheader()
        w.writerows(per_img)
    print(f"\n  明细 -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
