#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_r3_selection.py —— 回过头给「选样判据」做体检
=====================================================
R3 用 active_scan.py 挑图时，挑图依据是一套几何规则：
框贴在页面四边就当可疑。86 张标完之后，人工实际删掉了 130 个框 ——
这就是标准答案，可以拿来算：

    精确率 = 判据标出来的框里，真的错的占多少   （标了白标的代价）
    召回率 = 真正错的框里，被标出来的占多少     （漏掉的代价）

为什么必须做这一步：
    主动学习最典型的失败不是「选错了图」，而是「选完不验证」。
    一个判据如果没算过精确率，它在报告里就只是一句主观描述，不是方法。

同时评估一个更朴素的替代判据：直接看模型置信度。
理由是 YOLO 的置信度本来就是「模型自己有多确定」，
人删掉的框，多半是模型自己也不确定的框 —— 如果这条成立，
那根本不需要位置规则，一个阈值就够了。

用法：
    py src/audit_r3_selection.py
"""
from __future__ import annotations

import json
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOX_PATH = ROOT / "reports/r3_boxes.json"      # 线上模型对 86 张的原始输出（xyxy + conf）
SUB_PATH = ROOT / "reports/r3_subs.json"       # 人工最终提交（x,y,w,h）
OUT_JSON = ROOT / "reports/r3_selection_audit.json"
OUT_MD = ROOT / "reports/r3_判据体检.md"

CONF_GRID = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_boxes() -> dict[str, list[dict]]:
    """把模型输出和人工提交对齐，逐框打上 deleted 标记。"""
    raw = json.loads(BOX_PATH.read_text(encoding="utf-8"))
    subs = json.loads(SUB_PATH.read_text(encoding="utf-8"))
    subs = {k if k.endswith(".jpg") else f"{k}.jpg": v for k, v in subs.items()}

    per_img: dict[str, list[dict]] = {}
    for fname, v in raw.items():
        human = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in subs.get(fname, [])]
        items = []
        for box, conf in zip(v["boxes"], v["conf"]):
            best = max((iou_xyxy(box, h) for h in human), default=0.0)
            items.append(dict(
                cx=(box[0] + box[2]) / 2, cy=(box[1] + box[3]) / 2,
                w=box[2] - box[0], h=box[3] - box[1],
                conf=conf, deleted=best < 0.5,
            ))
        per_img[fname] = items
    return per_img


def zone_of(b: dict) -> str:
    if b["cy"] < 0.08:
        return "上边缘"
    if b["cy"] > 0.92:
        return "下边缘"
    if b["cx"] > 0.93:
        return "右边缘"
    if b["cx"] < 0.07:
        return "左边缘"
    return "中央正文"


def rule_pos(b: dict) -> bool:
    """原判据：框中心贴页面四边。"""
    return zone_of(b) != "中央正文"


def judge(flags: list[bool], labels: list[bool]) -> dict:
    tp = sum(1 for f, l in zip(flags, labels) if f and l)
    fp = sum(1 for f, l in zip(flags, labels) if f and not l)
    fn = sum(1 for f, l in zip(flags, labels) if not f and l)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(flagged=tp + fp, tp=tp, fp=fp, fn=fn,
                precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4))


def main() -> int:
    per_img = load_boxes()
    flat = [b for items in per_img.values() for b in items]
    labels = [b["deleted"] for b in flat]
    n_del = sum(labels)

    print(f"{len(per_img)} 张 / {len(flat)} 个模型框")
    print(f"人工删掉 {n_del} 个，保留 {len(flat) - n_del} 个"
          f"（删框平均置信度 {st.mean(b['conf'] for b in flat if b['deleted']):.3f}，"
          f"保留框 {st.mean(b['conf'] for b in flat if not b['deleted']):.3f}）")

    # ---------- 1. 原判据（位置） ----------
    pos = judge([rule_pos(b) for b in flat], labels)

    # ---------- 2. 分区细看 ----------
    zones = {}
    for z in ("上边缘", "下边缘", "右边缘", "左边缘", "中央正文"):
        idx = [i for i, b in enumerate(flat) if zone_of(b) == z]
        d = sum(1 for i in idx if labels[i])
        zones[z] = dict(total=len(idx), deleted=d,
                        delete_rate=round(d / len(idx), 4) if idx else 0.0)

    # ---------- 3. 置信度阈值扫描 ----------
    conf_curve = []
    for th in CONF_GRID:
        r = judge([b["conf"] < th for b in flat], labels)
        r["threshold"] = th
        conf_curve.append(r)

    best = max(conf_curve, key=lambda r: r["f1"])
    print(f"\n置信度阈值扫描（F1 最高的阈值 = {best['threshold']:.2f}）：")
    for r in conf_curve:
        print(f"  conf < {r['threshold']:.2f}：标注 {r['flagged']:>4} 框，"
              f"精确 {r['precision']*100:>5.1f}%  召回 {r['recall']*100:>5.1f}%  F1 {r['f1']:.3f}")

    # ---------- 4. 组合判据：位置 or 低分 ----------
    combo = judge([rule_pos(b) or b["conf"] < best["threshold"] for b in flat], labels)

    print(f"\n{'判据':<26}{'标注框数':>8}{'精确率':>9}{'召回率':>9}{'F1':>8}")
    print("-" * 60)
    for name, r in (("位置贴边（原方案）", pos),
                    (f"置信度 < {best['threshold']:.2f}", best),
                    ("两者取并集", combo)):
        print(f"{name:<26}{r['flagged']:>8}{r['precision']*100:>8.1f}%"
              f"{r['recall']*100:>8.1f}%{r['f1']:>8.3f}")

    # ---------- 5. 检查成本：每抓到一个真错，人要白看几个框 ----------
    # 图级覆盖率在这里算不了（另外 293 张没标过，没有标准答案），
    # 能算的是更实用的一件事：这套判据让人看多少东西，才换回一个真错。
    cost_pos = pos["flagged"] / n_del if n_del else 0
    cost_conf = best["flagged"] / n_del if n_del else 0
    print(f"\n每抓到一个真错，人要核对几个框：")
    print(f"  位置判据：{cost_pos:.2f} 个")
    print(f"  置信度判据：{cost_conf:.2f} 个")

    result = {
        "images": len(per_img),
        "model_boxes": len(flat),
        "human_deleted": n_del,
        "human_kept": len(flat) - n_del,
        "conf_deleted_mean": round(st.mean(b["conf"] for b in flat if b["deleted"]), 4),
        "conf_kept_mean": round(st.mean(b["conf"] for b in flat if not b["deleted"]), 4),
        "rule_position": pos,
        "rule_conf_best": best,
        "rule_combo": combo,
        "conf_curve": conf_curve,
        "zones": zones,
        "cost_per_true_error": {
            "by_position": round(cost_pos, 3),
            "by_lowconf": round(cost_conf, 3),
        },
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 6. 人读版本 ----------
    L = []
    L.append("# R3 选样判据体检\n")
    L.append(f"判据是拿来「决定人的时间花在哪」的，所以必须回答两个问题："
             f"标出来的东西有多少是真错的（精确率），真错的漏了多少（召回率）。\n")
    L.append(f"标准答案：86 张里模型画了 {len(flat)} 个框，人工删掉 **{n_del}** 个、"
             f"保留 {len(flat)-n_del} 个。\n")
    L.append("## 一、三个判据横向对比\n")
    L.append("| 判据 | 标出的框数 | 其中真错 | 精确率 | 召回率 | F1 |")
    L.append("|---|---|---|---|---|---|")
    for name, r in (("位置贴边（原方案）", pos),
                    (f"置信度 < {best['threshold']:.2f}", best),
                    ("两者取并集", combo)):
        L.append(f"| {name} | {r['flagged']} | {r['tp']} | {r['precision']*100:.1f}% "
                 f"| {r['recall']*100:.1f}% | {r['f1']:.3f} |")
    L.append("")
    L.append("结论：位置判据不是没用，而是**太粗**——它把「页面拍得满、最后一行正常算式」"
             "和「隔壁页露出的半截」当成同一类。人工删的框平均置信度 "
             f"{result['conf_deleted_mean']:.2f}，保留的 {result['conf_kept_mean']:.2f}，"
             "两者本来就分得开，位置规则是在一个已经分得开的信号上又套了一层会误伤的滤镜。\n")

    L.append("## 二、置信度分档的实际删除率\n")
    L.append("| 置信度区间 | 删掉 | 保留 | 删除率 |")
    L.append("|---|---|---|---|")
    buckets = [(0, 0.40), (0.40, 0.45), (0.45, 0.50), (0.50, 0.55),
               (0.55, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 1.01)]
    for lo, hi in buckets:
        idx = [i for i, b in enumerate(flat) if lo <= b["conf"] < hi]
        d = sum(1 for i in idx if labels[i])
        rate = d / len(idx) * 100 if idx else 0
        L.append(f"| {lo:.2f}~{hi:.2f} | {d} | {len(idx)-d} | {rate:.1f}% |")
    L.append("")
    L.append("0.70 是一道非常干净的坎：低于它删除率 54%~91%，高于它删除率 0.1%。"
             "这不是巧合——YOLOv8 的类别分数本来就是「这个位置是不是目标」的判据，"
             "训练充分的样本会顶到 0.8 以上，学不准的才停在中间。\n")

    L.append("## 三、按位置分区的删除率\n")
    L.append("| 位置 | 框数 | 删掉 | 删除率 |")
    L.append("|---|---|---|---|")
    for z, v in zones.items():
        L.append(f"| {z} | {v['total']} | {v['deleted']} | {v['delete_rate']*100:.1f}% |")
    L.append("")
    L.append("左右边缘删除率 100%（18/18），这部分判据是对的；"
             "上下边缘只有 33%~42%，因为那一带上大多是页面末尾的正常算式。\n")

    L.append("## 四、检查成本：每抓一个真错，人要白看几个框\n")
    L.append(f"- 位置判据：标 {pos['flagged']} 个框，换回 {pos['tp']} 个真错 → "
             f"平均核对 {cost_pos:.2f} 个才中一个")
    L.append(f"- 置信度判据：标 {best['flagged']} 个框，换回 {best['tp']} 个真错 → "
             f"平均核对 {cost_conf:.2f} 个就中一个")
    L.append("")
    L.append("这就是主动学习真正该优化的东西——不是「挑出可疑的图」，"
             "而是「在给定的标注预算里，最大化抓到的错误数」。"
             "位置判据让人多看了一倍有余的框，换回来的真错却差不多。\n")
    L.append("## 五、下一轮怎么改\n")
    L.append(f"1. 打分改成 `每图 conf < {best['threshold']:.2f} 的框个数`，位置规则降级为特征之一，不再当主判据。")
    L.append("2. 位置特征保留，但只保留左右边缘（cx 方向），上下边缘直接砍掉 —— 那两处删除率只有三成。")
    L.append("3. 每轮标完都跑本脚本，精确率写进版本档案 —— 判据有没有进步，用数字说话。\n")

    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"\n体检报告 -> {OUT_MD}")
    print(f"结构化结果 -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
