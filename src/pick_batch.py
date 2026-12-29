#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pick_batch.py —— 从图库里随机抽一批图，用于一轮数据增量
========================================================
为什么要「随机」，而不是「挑难的」：

  R1 那一轮的 8 张图是为了做 A/B 对照实验按难度配对挑出来的
  （分别覆盖 糊+暗 / 糊 / 中 / 清晰 四档），结果它们的构图和主体数据不一致
  —— 有接近正方形的局部裁剪图，行距也不一样。
  用它们训练，等于让模型去适应一批和考试卷子不同版式的练习纸，
  指标反而下降。

  这次改成纯随机。理由很简单：**业务里的图是随机来的，测试集也是随机抽的，
  训练集凭什么可以挑？** 训练分布必须和真实分布一致，这是数据工作的底线。

排除规则（三条，缺一不可）：
  1. 锁定测试集 58 张 —— 绝对不能用，用了就是数据泄漏，整份报告作废
  2. 冷启动集 30 张 —— 已在 dv0.1 里
  3. A/B 对照 14 张 —— 已用，且属于实验组/对照组样本

用法：
    py src/pick_batch.py --n 100 --tag b100
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/images"
COLD = ROOT / "data/coldstart/manifest_coldstart.csv"
TIMING = ROOT / "data/timing/manifest_timing.csv"
LOCKED = ROOT / "data/test_locked/eval_list.txt"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="b100")
    ap.add_argument("--seed", type=int, default=20261111)
    args = ap.parse_args()

    out = ROOT / "data" / args.tag
    if (out / "manifest.csv").exists():
        print(f"[X] {out} 已存在，先删掉或换 --tag")
        return 1
    (out / "images").mkdir(parents=True, exist_ok=True)

    # ---- 已用集合 ----
    used = set()
    with open(COLD, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            used.add(Path(r["src_file"]).name)
    print(f"冷启动已用 {len(used)} 张")

    n_before = len(used)
    with open(TIMING, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            used.add(Path(r["origin"]).name)
    print(f"A/B 对照已用 {len(used) - n_before} 张")

    locked = {Path(line.strip()).name for line in LOCKED.read_text().splitlines()
              if line.strip()}
    print(f"锁定测试集 {len(locked)} 张（必须排除）")

    # ---- 候选池 ----
    cands = []
    for split in ("train", "val"):
        for p in sorted((RAW / split).glob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            if p.name in used or p.name in locked:
                continue
            cands.append((p, split))
    print(f"可用候选 {len(cands)} 张（已扣掉已用与测试集）")

    if len(cands) < args.n:
        print(f"[X] 候选不足：需要 {args.n}，只有 {len(cands)}")
        return 1

    rng = random.Random(args.seed)
    picked = rng.sample(cands, args.n)

    rows = []
    for i, (src, split) in enumerate(sorted(picked, key=lambda t: t[0].name), 1):
        name = f"{args.tag}_{i:03d}.jpg"
        shutil.copy2(src, out / "images" / name)
        rows.append({
            "file": name,
            "source_file": src.name,
            "src_split": split,
            "sha256": sha256(src)[:16],
        })

    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    meta = {
        "tag": args.tag, "n": len(rows), "seed": args.seed,
        "pool_size": len(cands),
        "excluded": {"locked_test": len(locked), "already_used": len(used)},
        "sampling": "纯随机（random.sample），不做难度分层",
        "reason": "训练分布必须与真实业务分布一致；刻意挑难图会引入版式偏差",
    }
    (out / "sampling.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n已抽取 {len(rows)} 张 → {out}")
    print(f"  种子 {args.seed}，候选池 {len(cands)}")
    print(f"  前 3 张：{[r['source_file'] for r in rows[:3]]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
