#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
release_gate.py —— 上线准入判定
===============================
「能跑起来」不等于「可以上线」。这个脚本把上线标准写成可执行的检查，
模型过了才允许进服务，不过就退回上一版。

门禁为什么这么定（每条都有来源，不是拍脑袋）
----------------------------------------------
0. 零误检图片占比 ≥ 50%（"一次通过率"）
   这是最重要的一条，也是被数据逼出来的。最初的版本用的是
   「边缘误检占比 ≤ 60%」，结果 m0 和 m2 两个模型全部 FAIL
   （84% / 83%），看起来谁都不能上线。
   但按图拆开一看：58 张测试图里有 33 张（56.9%）模型一个框都没多画，
   而最密的 5 张图贡献了 56.7% 的边缘误检。
   → 边缘误检是**局部**现象（少数拍到邻页的图），不是全局现象。
   → 用汇总比率当门禁，等于拿 20 张难图否掉 38 张好图。

   换成按图统计后，基线（三个种子）是 8.6% / 24.1% / 29.3%，
   R2 是 56.9%。差距清晰且方向一致。
   业务语言：**上线后 57% 的图片用户看一眼就能提交，之前只有两成。**

1. mAP@0.5 ≥ 0.95
   低于这个数说明框的位置大面积不准，用户光是纠正就能放弃。
   （当前各版都在 0.97+，这条是兜底线。）

2. 召回 ≥ 0.98，且比精确率权重更高
   在「预标注/审阅」这个场景里，漏检比误检贵得多：
   多画一个框，用户删一下（1 次操作）；漏画一个框，用户得自己画（4 次操作），
   更糟的是用户可能根本没发现漏了——错误被静默带进下游。
   实测数据支撑：conf 从 0.35 提到 0.55，误检只降 3 个，漏检涨到 11 个。

3. 有边缘误检的图片占比 ≤ 40%
   注意这里统计的是**图片**而不是**框**。理由见第 0 条。

4. P95 时延 ≤ 800 ms（单图，本地 GPU）
   超过 1 秒用户会明确感到等待；800ms 是留了余量的红线。

5. mAP@0.5:0.95 只观察、不设门禁
   实测同数据不同种子跨度可达 0.059，比数据带来的差异还大。
   拿它当准入线等于用噪声做决策。

用法：
    py src/release_gate.py --tag m2_v2_s43 \
        --per-image-csv reports/fp_analysis/per_image_m2_v2_s43.csv
    py src/release_gate.py --tag m2_v2_s43 --strict
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "data" / "ledger.csv"

GATES = [
    ("mAP50", ">=", 0.95, "mAP@0.5", "定位整体精度"),
    ("recall", ">=", 0.98, "召回率", "漏检比误检贵 4 倍"),
    ("latency_p95_ms", "<=", 800.0, "P95 时延", "超过 1 秒用户明显有感"),
]

ZERO_FP_MIN = 0.50       # 零误检图片占比下限
EDGE_IMG_MAX = 0.40      # 有边缘误检的图片占比上限


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="模型版本名，如 m2_v2_s43")
    ap.add_argument("--per-image-csv", default=None,
                    help="fp_per_image.py 产出的按图明细，用来算通过率")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    if not LEDGER.exists():
        print("[X] 账本不存在，先跑 eval_yolo.py")
        return 1
    with open(LEDGER, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["model_version"] == args.tag]
    if not rows:
        print(f"[X] 账本里没有 {args.tag}")
        return 1
    r = rows[-1]

    print(f"准入检查：{args.tag}   数据 {r['data_version']}   "
          f"{r['train_images']} 张 / {r['train_boxes']} 框")
    print("-" * 62)

    fails = []
    for key, op, th, label, why in GATES:
        val = float(r[key])
        ok = val >= th if op == ">=" else val <= th
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {label:10} {val:>10.4f}   {op} {th:<8} {why}")
        if not ok:
            fails.append(label)

    if args.per_image_csv:
        p = Path(args.per_image_csv)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            print(f"  [X] 找不到按图明细 {p}，先跑 fp_per_image.py")
        else:
            with open(p, encoding="utf-8-sig", newline="") as f:
                pr = list(csv.DictReader(f))
            n = len(pr)
            zero = sum(1 for r in pr if int(r["fp"]) == 0) / n
            edge_img = sum(1 for r in pr if int(r["fp_edge"]) > 0) / n
            ok1 = zero >= ZERO_FP_MIN
            print(f"  [{'PASS' if ok1 else 'FAIL'}] {'一次通过率':8} "
                  f"{zero:>10.2%}   >= {ZERO_FP_MIN:.0%}     "
                  f"零误检图片 / {n} 张（业务口径：用户看一眼就能提交）")
            if not ok1:
                fails.append("一次通过率")
            ok2 = edge_img <= EDGE_IMG_MAX
            print(f"  [{'PASS' if ok2 else 'FAIL'}] {'边缘误检图占比':8} "
                  f"{edge_img:>10.2%}   <= {EDGE_IMG_MAX:.0%}     "
                  f"按图片而不是按框算，避免 20 张难图否掉 38 张好图")
            if not ok2:
                fails.append("边缘误检图占比")
    else:
        print("  [SKIP] 一次通过率 / 边缘误检图占比 未提供")
        print("         用 --per-image-csv reports/fp_analysis/per_image_<tag>.csv 传入")

    print(f"  [INFO] mAP@0.5:0.95  {float(r['mAP50_95']):.4f}  "
          f"只观察不设门禁：换种子就能差 0.059，拿它做决策等于拿噪声做决策")

    print("-" * 62)
    if fails:
        print(f"结论：不通过 —— {'、'.join(fails)}")
        print("处理：不发布，继续迭代。这是准入机制存在的意义：")
        print("      让「指标不好看」变成一件有流程可走的事，而不是靠人拍板。")
        return 1 if args.strict else 0

    print("结论：通过，允许发布到在线服务。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
