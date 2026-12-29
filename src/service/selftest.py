#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selftest.py —— 在线服务端到端自测
=================================
不打开浏览器也能验证整条闭环：上传 → 拿框 → 模拟用户纠错 → 看回流判定。

为什么要有这个
    前端好看不等于后端对。答辩演示时如果现场手滑，很难说清是运气还是功能。
    这个脚本跑一遍，把四种典型情形都覆盖掉：

      A 原样提交        → skip_no_change（用户什么都没改，不该回流）
      B 只挪一个框      → skip_drift（位置习惯差异，不该回流）
      C 删掉一个框      → reflow_enqueued（误检，该回流）
      D 补一个框        → reflow_enqueued（漏检，该回流）
      E 同一张再删一次  → skip_dup（去重生效）

用法：
    py src/service/selftest.py --port 8077
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]


def show(tag: str, v: dict) -> None:
    print(f"  [{tag}] action={v['action']}")
    print(f"         {v['reason']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--image", default="data/b100/images/b100_001.jpg")
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    img = ROOT / args.image
    if not img.exists():
        print(f"[X] 找不到测试图 {img}")
        return 1

    print(f"测试图：{args.image}")
    with open(img, "rb") as f:
        r = requests.post(f"{base}/api/predict",
                          files={"file": (img.name, f, "image/jpeg")}, timeout=120)
    if r.status_code != 200:
        print(f"[X] 推理接口返回 {r.status_code}: {r.text[:300]}")
        return 1
    d = r.json()
    boxes = d["boxes"]
    print(f"  模型画了 {len(boxes)} 个框，耗时 {d['latency_ms']} ms，"
          f"模型 {d['model_tag']}")
    if not boxes:
        print("[X] 没画出框，换一张图再试")
        return 1

    def fb(bs, verdict="edited"):
        rr = requests.post(f"{base}/api/feedback",
                           json={"request_id": d["request_id"], "boxes": bs,
                                 "verdict": verdict}, timeout=60)
        return rr.json()

    print("\nA. 原样提交（应判 skip_no_change）")
    show("A", fb(boxes, "correct"))

    print("\nB. 把第一个框整体下移 2%（应判 skip_drift）")
    moved = [dict(b) for b in boxes]
    s = 0.02
    moved[0] = {k: (v + s if k in ("y1", "y2") else v)
                for k, v in moved[0].items()}
    show("B", fb(moved))

    print("\nC. 删掉一个框（应判 reflow_enqueued）")
    show("C", fb(boxes[:-1]))

    print("\nD. 同一张图再提交一次删框（应判 skip_dup）")
    show("D", fb(boxes[:-1]))

    # E 换一张图，模拟「漏检」
    other = ROOT / "data/b100/images/b100_005.jpg"
    if other.exists():
        print(f"\nE. 换图 {other.name}，补一个框模拟漏检（应判 reflow_enqueued）")
        with open(other, "rb") as f:
            r2 = requests.post(f"{base}/api/predict",
                               files={"file": (other.name, f, "image/jpeg")},
                               timeout=120)
        d2 = r2.json()
        extra = {"x1": 0.05, "y1": 0.05, "x2": 0.30, "y2": 0.09}
        rr = requests.post(f"{base}/api/feedback",
                           json={"request_id": d2["request_id"],
                                 "boxes": d2["boxes"] + [extra],
                                 "verdict": "edited"}, timeout=60)
        show("E", rr.json())

    st = requests.get(f"{base}/api/stats", timeout=30).json()
    print("\n服务统计")
    for k in ("requests", "feedback", "corrected", "reflow_enqueued",
              "latency_p50_ms", "latency_p95_ms"):
        print(f"  {k:18} {st[k]}")
    print(f"  error_kinds        {st['error_kinds']}")
    print(f"  quota              {st['quota']} / 上限 {st['quota_cap']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
