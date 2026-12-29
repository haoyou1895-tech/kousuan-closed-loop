#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pick_timing.py —— 挑预标注对照实验用的图（A 组纯手工 / B 组预标注改错）
=======================================================================
第 2 项（15 分）要的是「预标注 vs 纯手工在单张校正耗时、漏标率上的对照」。
这个数字只能实测，事后补就是编。所以实验设计必须在一开始就搭对。

三条设计纪律（否则数据没法用）：

1. **两组难度必须匹配。** 如果 A 组全是清晰图、B 组全是糊图，
   测出来的差异有一部分是"图难不难"造成的，不是"有没有预标注"造成的。
   所以按 清晰度×亮度 分层配对抽取：每层给 A 一张、B 一张。

2. **两组不能是同一批图。** 同一张图标两遍，第二遍靠记忆，耗时会假性下降。
   这叫记忆效应（memory effect），是计时实验最常见的污染源。

3. **两组不能包含冷启动集或测试集。** 前者用户见过（标过），后者必须保持封存。
   所以候选池 = 全部 − 冷启动 30 张 − 锁定测试集 58 张。

用法：
    py src/pick_timing.py            # 干跑
    py src/pick_timing.py --write    # 落盘到 data/timing/{A,B}
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pick_coldstart import (BRIGHT_BINS, SHARP_BINS, collect_pool,  # noqa: E402
                            measure)

ROOT = Path(__file__).resolve().parent.parent
POOL_IMG = ROOT / "data/raw/images"
LOCKED = ROOT / "data/test_locked/images"
CS_MANIFEST = ROOT / "data/coldstart/manifest_coldstart.csv"
OUT = ROOT / "data/timing"

# 16 张 = A 8 + B 8，按层 1:1 配对
# 分配依据：模糊层最容易出差异，给 4 对；中间 2 对；清晰 2 对
PAIR_QUOTA = {("blur", "dark"): 1, ("blur", "normal"): 2, ("blur", "bright"): 1,
              ("mid", "dark"): 0, ("mid", "normal"): 2, ("mid", "bright"): 0,
              ("sharp", "dark"): 1, ("sharp", "normal"): 1, ("sharp", "bright"): 0}


def load_excluded() -> set[str]:
    """冷启动集 + 锁定测试集，一个字都不能进对照组。"""
    ex: set[str] = set()
    with open(CS_MANIFEST, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ex.add(row["src_file"])
    for p in LOCKED.glob("*"):
        ex.add(p.name)
    return ex


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    excluded = load_excluded()
    print(f"排除：冷启动+测试集 共 {len(excluded)} 个文件名")

    pool = []
    for p in collect_pool():
        if p["path"].name in excluded:
            continue
        pool.append(p)
    print(f"可用候选：{len(pool)} 张")

    # 按层归堆
    layers: dict[tuple[str, str], list] = {}
    for p in pool:
        layers.setdefault((p["sharp_bin"], p["bright_bin"]), []).append(p)

    pairs = []
    for (sb, bb), want in PAIR_QUOTA.items():
        cand = sorted(layers.get((sb, bb), []), key=lambda x: x["path"].name)
        if len(cand) < want * 2:
            print(f"  [!] 层 {sb}/{bb} 只有 {len(cand)} 张，需要 {want*2}，按实际取")
            want = len(cand) // 2
        # 交替取：偶数张给 A，奇数张给 B —— 同层内两个组的难度分布最接近
        picked = cand[: want * 2]
        for i in range(want):
            pairs.append({"layer": f"{sb}/{bb}",
                          "A": picked[i * 2], "B": picked[i * 2 + 1]})

    print(f"\n配成 {len(pairs)} 对（A/B 各 {len(pairs)} 张）")
    for pr in pairs:
        print(f"  {pr['layer']:16} A={pr['A']['path'].name:10} B={pr['B']['path'].name}")

    if not args.write:
        print("\n[干跑] 用 --write 落盘")
        return 0

    for g in ("A", "B"):
        (OUT / g / "images").mkdir(parents=True, exist_ok=True)
        (OUT / g / "labels").mkdir(parents=True, exist_ok=True)

    rows = []
    for i, pr in enumerate(pairs, 1):
        for g in ("A", "B"):
            src = pr[g]["path"]
            new = f"tm_{i:02d}_{g}.jpg"
            shutil.copy2(src, OUT / g / "images" / new)
            # 真值只留在本地，用于事后算漏标率；不进 Label Studio
            lab = POOL_IMG / ".." / "labels" / src.stem
            rows.append({"group": g, "file": new, "origin": src.name,
                         "layer": pr["layer"].replace("/", "-"),
                         "sharpness": round(pr[g]["sharpness"], 1),
                         "brightness": round(pr[g]["brightness"], 1)})

    with open(OUT / "manifest_timing.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n已写入 {OUT}")
    print(f"  A 组（纯手工）{len(pairs)} 张 → data/timing/A/images")
    print(f"  B 组（预标注）{len(pairs)} 张 → data/timing/B/images")
    print("  清单：data/timing/manifest_timing.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
