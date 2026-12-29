#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_edits.py —— 逐框核对「人到底改了哪些框」
===============================================
为什么不能只看框数差：

  30 个框变成 30 个，可能是"一个没动"，也可能是"删了 1 个又补了 1 个"。
  数量差为零，背后的介入次数完全不同。所以必须做集合匹配。

做法：
  预测框 47 个、提交框 45 个，两两算重叠度（IoU）。
  对每个预测框，去找提交框里跟它最像的那个：
      IoU ≥ 0.5  → 说明这个框被留下了（可能拖过边，算"改位置"）
      IoU < 0.5  → 说明这个预测框被删掉了
  反过来对每个提交框做一遍，找不着对应的 → 说明是人补画的。

  最后按位置统计被删的框落在哪：页眉(y<0.12)、正文、页脚(y>0.88)。

用法：
    py src/audit_edits.py --project 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ls_client import LSClient  # noqa: E402


def to_xyxy(v: dict) -> tuple:
    x, y = v["x"] / 100.0, v["y"] / 100.0
    return (x, y, x + v["width"] / 100.0, y + v["height"] / 100.0)


def iou(a: tuple, b: tuple) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def zone(box: tuple) -> str:
    cy = (box[1] + box[3]) / 2
    if cy < 0.12:
        return "页眉"
    if cy > 0.88:
        return "页脚"
    return "正文"


def boxes_of(obj_list: list[dict]) -> list[tuple]:
    out = []
    for o in obj_list:
        if o.get("type") == "rectanglelabels":
            out.append(to_xyxy(o["value"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=int, default=3)
    ap.add_argument("--th", type=float, default=0.5, help="IoU 低于此值视为被删/新增")
    args = ap.parse_args()

    ls = LSClient.from_env()
    tasks = ls.request("GET", f"/api/tasks/?project={args.project}&page_size=200")["tasks"]

    print(f"{'任务':<5}{'图':<14}{'预':>4}{'交':>4}{'删':>4}{'补':>4}{'拖':>4}   被删位置")
    print("-" * 78)

    grand = {"pred": 0, "sub": 0, "del": 0, "add": 0, "move": 0, "keep": 0}
    del_zones: list[str] = []

    for t in tasks:
        d = ls.request("GET", f"/api/tasks/{t['id']}/")
        preds = []
        for p in d.get("predictions") or []:
            preds += boxes_of(p.get("result") or [])
        subs = []
        for a in d.get("annotations") or []:
            if not a.get("was_cancelled"):
                subs += boxes_of(a.get("result") or [])

        deleted, moved = [], 0
        for pb in preds:
            best = max((iou(pb, sb) for sb in subs), default=0.0)
            if best < args.th:
                deleted.append(pb)
            elif best < 0.85:
                moved += 1  # 留下了但边被动过

        added = [sb for sb in subs
                 if max((iou(sb, pb) for pb in preds), default=0.0) < args.th]

        name = t["data"]["image"].split("-")[-1].replace(".jpg", "")
        zs = [zone(b) for b in deleted]
        del_zones += zs
        print(f"{t['id']:<5}{name:<14}{len(preds):>4}{len(subs):>4}"
              f"{len(deleted):>4}{len(added):>4}{moved:>4}   {'/'.join(zs) if zs else '-'}")

        grand["pred"] += len(preds); grand["sub"] += len(subs)
        grand["del"] += len(deleted); grand["add"] += len(added)
        grand["move"] += moved; grand["keep"] += len(subs) - len(added)

    print("-" * 78)
    p, s = grand["pred"], grand["sub"]
    touch = grand["del"] + grand["add"] + grand["move"]
    print(f"预标注 {p} 框 → 提交 {s} 框")
    print(f"  被删 {grand['del']}  人补画 {grand['add']}  拖过边 {grand['move']}"
          f"  原样保留 {grand['keep']}")
    print(f"  介入动作 {touch} 次 → 介入率 {touch/max(s,1)*100:.1f}%")
    if del_zones:
        from collections import Counter
        print(f"  被删框位置分布：{dict(Counter(del_zones))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
