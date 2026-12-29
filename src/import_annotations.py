#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
import_annotations.py —— 把历史标注通过 API 写回 Label Studio
==============================================================
为什么要有这一步：

  我们决定「冷启动集复用前期标注资产」。但资产不能只躺在 csv/txt 里，
  必须回到标注平台，成为**平台里可查看、可修改、可导出的一条条标注**。
  否则第 3 项要求的「标注结果经 API 导出为 YOLO 可训练格式」就成了空话——
  数据从没进过平台，谈什么从平台导出。

两种坐标系的差别（这是本文件唯一的技术难点）：

  YOLO txt     :  class  cx  cy  w  h     （全部归一化到 0~1，中心点+宽高）
  Label Studio :  x  y  width  height     （全部是百分比 0~100，左上角+宽高）

  所以要做两步换算：中心点 → 左上角；0~1 → 0~100。
  写错任意一步，框会整体偏移半个自身尺寸，而且看上去"好像也对"——最难查的那种错。

用法：
    py src/import_annotations.py            # 干跑，只统计
    py src/import_annotations.py --write    # 真写入
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ls_client import LSClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LABEL_DIR = ROOT / "data/coldstart/labels"
PROJECT_ID = 1

TASK_RE = re.compile(r"(cs_\d+)")


def yolo_to_ls(line: str, img_w: int, img_h: int) -> dict | None:
    """一行 YOLO 标注 → 一个 Label Studio result 对象。"""
    parts = line.split()
    if len(parts) < 5:
        return None
    cx, cy, w, h = (float(x) for x in parts[1:5])

    # 中心点 → 左上角（都在 0~1 空间里算，最后统一乘 100）
    x = (cx - w / 2) * 100.0
    y = (cy - h / 2) * 100.0

    # 裁到画面内：YOLO 偶尔会有超出 0~1 的框，LS 会拒绝
    x = max(0.0, min(100.0, x))
    y = max(0.0, min(100.0, y))
    bw = min(100.0 - x, w * 100.0)
    bh = min(100.0 - y, h * 100.0)
    if bw <= 0.1 or bh <= 0.1:
        return None

    return {
        "from_name": "bbox",
        "to_name": "image",
        "type": "rectanglelabels",
        "original_width": img_w,
        "original_height": img_h,
        "image_rotation": 0,
        "value": {
            "x": round(x, 3), "y": round(y, 3),
            "width": round(bw, 3), "height": round(bh, 3),
            "rotation": 0,
            "rectanglelabels": ["formula_row"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--project", type=int, default=PROJECT_ID)
    args = ap.parse_args()

    ls = LSClient.from_env()

    r = ls.request("GET", f"/api/tasks/?project={args.project}&page_size=100")
    tasks = r["tasks"]
    print(f"项目 {args.project} 共 {len(tasks)} 个任务，已有标注 {r['total_annotations']} 条")

    done = 0
    for t in tasks:
        img = t["data"]["image"]
        m = TASK_RE.search(img)
        if not m:
            print(f"  [!] 任务 {t['id']} 认不出编号：{img}")
            continue
        cid = m.group(1)
        lf = LABEL_DIR / f"{cid}.txt"
        if not lf.exists():
            print(f"  [!] 缺标注文件 {lf.name}")
            continue

        # 尺寸直接从磁盘原图读，比从接口猜更可靠
        from PIL import Image
        src = ROOT / "data/coldstart/images" / f"{cid}.jpg"
        with Image.open(src) as im:
            iw, ih = im.size

        results = []
        for line in lf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = yolo_to_ls(line, iw, ih)
                if obj:
                    results.append(obj)

        if not results:
            continue

        if args.write:
            ls.request("POST", f"/api/tasks/{t['id']}/annotations/",
                       {"result": results, "lead_time": 0})
        done += 1
        if done % 5 == 0:
            print(f"  已处理 {done}/{len(tasks)}")

    print(f"\n{'写入' if args.write else '干跑'}完成：{done} 个任务")
    if args.write:
        p = ls.get_project(args.project)
        print(f"项目现在的标注数：{p.get('task_number')} 任务 / "
              f"{ls.request('GET', f'/api/tasks/?project={args.project}&page_size=1')['total_annotations']} 标注")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
