#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_dv1_1.py —— dv1.0 的修正版：剔除口径不一致的边缘标注
==========================================================
背景（这是真实发生的一次数据事故，不是假想）：

  dv1.0 新增的 8 张里，tm_02_B 这一张在右侧被标注了 8 个框，
  框住的是「邻页露出的半截算式」（88×9、99×、78× 这类被纸边切断的内容）。
  而 dv0.1 的基准口径是：只标本页完整算式行，被切断的邻页内容不标。

  后果是可测量的：重训后 m1_v1 的右侧邻页误检从 75 涨到 89，
  左侧从 32 涨到 58，mAP@0.5 从 0.9819 掉到 0.9716。

  也就是说 —— 加数据反而让模型变差，原因不是「数据不够」，
  而是「新数据的标注口径和旧数据不一致，模型学了两套标准」。

本脚本做一件事：
  把这些口径不一致的边缘标注剔掉，生成 dv1.1，用于验证上述归因。

剔除规则（可复算，不靠人工一张张看）：
  框中心 cx > 0.88 或 cx < 0.12，且该图属于本轮新增样本 → 剔除。
  阈值 0.88/0.12 的依据：本页正文最外列框中心约 0.15/0.85，不会误伤。

注意：这一步只改「新样本」，不动 dv0.1 继承来的 30 张（那是基准口径）。

用法：
    py src/make_dv1_1.py --version dv1.1
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSIONS = ROOT / "data/versions"
PARENT = "dv1.0"

EDGE_L, EDGE_R = 0.12, 0.88


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="dv1.1")
    ap.add_argument("--parent", default=PARENT)
    args = ap.parse_args()

    src = VERSIONS / args.parent
    out = VERSIONS / args.version
    if not src.exists():
        print(f"[X] 父版本不存在：{src}")
        return 1
    if out.exists():
        print(f"[X] 版本已存在：{out}")
        return 1

    for sub in ("images", "labels"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    with open(src / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    dropped_total = 0
    per_image = []
    for r in rows:
        f_name = r["file"]
        shutil.copy2(src / "images" / f_name, out / "images" / f_name)

        lab_src = src / "labels" / f_name.replace(".jpg", ".txt")
        lines = lab_src.read_text().splitlines()

        # 只清洗本轮新增样本；dv0.1 继承的 30 张属于基准口径，原样保留
        keep, drop = [], 0
        if r["source"] == "prelabel_verified":
            for line in lines:
                p = line.split()
                if len(p) < 5:
                    continue
                cx = float(p[1])
                if cx > EDGE_R or cx < EDGE_L:
                    drop += 1
                    continue
                keep.append(line)
        else:
            keep = [ln for ln in lines if ln.strip()]

        if drop:
            per_image.append({"file": f_name, "dropped": drop,
                              "kept": len(keep)})
            dropped_total += drop

        (out / "labels" / f_name.replace(".jpg", ".txt")).write_text(
            "\n".join(keep) + "\n", encoding="utf-8")
        r["boxes"] = str(len(keep))

    fields = ["file", "boxes", "sha256", "source", "split", "width", "height",
              "from_version"]
    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] != "train"]
    (out / "train.txt").write_text(
        "\n".join((out / "images" / r["file"]).as_posix() for r in train) + "\n",
        encoding="utf-8")
    (out / "val.txt").write_text(
        "\n".join((out / "images" / r["file"]).as_posix() for r in val) + "\n",
        encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: train.txt\nval: val.txt\n"
        f"names:\n  0: formula_row\n", encoding="utf-8")

    boxes = sum(int(r["boxes"]) for r in rows)
    meta = {
        "version": args.version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "parent": args.parent,
        "delta": {
            "images": 0,
            "boxes_removed": dropped_total,
            "detail": per_image,
        },
        "rationale": (
            "dv1.0 重训后 mAP@0.5 由 0.9819 降至 0.9716，右侧邻页误检 75→89、"
            "左侧 32→58。归因指向标注口径冲突：新增样本 tm_02_B 里 8 个框框住了"
            "被纸边切断的邻页算式，与 dv0.1 基准口径（只标本页完整行）不一致。"
            "本版剔除这批边缘标注，用同一训练配置复训，验证该归因是否成立。"
        ),
        "clean_rule": f"新增样本中 cx>{EDGE_R} 或 cx<{EDGE_L} 的框剔除；继承样本不动",
        "counts": {"images": len(rows), "train": len(train), "val": len(val),
                   "boxes": boxes},
        "label_scheme": {"0": "formula_row"},
        "note": "对照组版本：与 dv1.0 仅差被剔除的边缘框，其余完全相同",
    }
    (out / "version.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"已生成 {out}")
    print(f"  {len(rows)} 张，框 {boxes} 个（剔除 {dropped_total} 个边缘框）")
    for d in per_image:
        print(f"  - {d['file']}: 剔除 {d['dropped']}，保留 {d['kept']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
