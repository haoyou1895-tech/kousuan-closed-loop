#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
timing_from_ls.py —— 从 Label Studio 本地库读出「纯手工 / 预标注」两组的实测耗时
================================================================================
第 2 项考核要的是「预标注 vs 纯手工在单张校正耗时上的对照」。这个数字只能实测，
事后补就是编。本脚本不做任何计时，只做一件事：把平台已经记下来的 lead_time 取出来、
配对、归一化。

数据来源：ls_data/label_studio.sqlite3 的 task_completion.lead_time
    lead_time = 从打开任务到点提交的秒数，由 Label Studio 自己记，
    人工无法回填，也不受本项目代码影响。

两个项目：
    project 2 = 计时对照-A纯手工（7 张，界面空白，从零画框）
    project 3 = 计时对照-B预标注（7 张，模型先画好，人只改）

三个必须写进结论的口径提醒（否则数字会被过度解读）：
    1. 前两张（2139.6 s / 926.5 s）含第一次用平台摸索界面的时间，是学习期，
       单列为"学习期"不参与配对比较，但也不删除——删了就成了挑数据。
    2. 两组不是同一批图（同一张图前后标两遍会有记忆效应），是按
       清晰度×亮度分层配对的 7 对。所以只能比分布，不能比逐张差值。
    3. B 组的秒数度量的是「审阅 + 少量修改」，不是「逐个核对」。
       它省的是手的动作，不是眼睛的工作——这条必须和秒数一起说。

用法：
    py src/timing_from_ls.py
"""
from __future__ import annotations

import json
import sqlite3
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "ls_data" / "label_studio.sqlite3"
OUT = ROOT / "reports" / "timing_ab.csv"

GROUPS = {2: "A 纯手工", 3: "B 预标注"}


def rows() -> list[dict]:
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute("""
        select c.project_id, c.task_id, t.data, c.lead_time, c.result, c.created_at
        from task_completion c join task t on t.id = c.task_id
        where c.project_id in (2, 3)
        order by c.project_id, c.task_id
    """)
    out = []
    for pid, tid, data, lead, result, ts in cur.fetchall():
        img = ""
        try:
            img = str(json.loads(data).get("image", "")).rsplit("-", 1)[-1]
        except Exception:
            pass
        nbox = 0
        try:
            for r in json.loads(result or "[]"):
                if "x" in (r.get("value") or {}):
                    nbox += 1
        except Exception:
            pass
        out.append(dict(group=GROUPS.get(pid, str(pid)), task=tid, image=img,
                        lead=round(lead, 1), boxes=nbox,
                        per_box=round(lead / nbox, 2) if nbox else 0.0,
                        at=ts[:19]))
    con.close()
    return out


def main() -> int:
    data = rows()
    if not data:
        print("没有找到 project 2/3 的完成记录")
        return 1

    # 学习期：第一次使用平台的两张，单独标出来，不进配对统计
    warm = [r for r in data if r["lead"] > 300]
    for r in data:
        r["phase"] = "学习期" if r["lead"] > 300 else "稳定期"

    print(f"{'组别':<10}{'任务':>5}{'图':>12}{'框数':>5}{'耗时(s)':>10}{'s/框':>7}  阶段")
    for r in data:
        print(f"{r['group']:<10}{r['task']:>5}{r['image']:>12}{r['boxes']:>5}"
              f"{r['lead']:>10.1f}{r['per_box']:>7.2f}  {r['phase']}")

    print()
    for g in ("A 纯手工", "B 预标注"):
        sub = [r for r in data if r["group"] == g and r["phase"] == "稳定期"]
        if not sub:
            continue
        ls = [r["lead"] for r in sub]
        pb = [r["per_box"] for r in sub]
        print(f"{g}  稳定期 {len(sub)} 张："
              f"中位 {st.median(ls):.1f} s/张，均值 {st.mean(ls):.1f} s/张，"
              f"区间 {min(ls):.1f}~{max(ls):.1f} s；"
              f"s/框 中位 {st.median(pb):.2f}")

    a = [r["lead"] for r in data if r["group"] == "A 纯手工" and r["phase"] == "稳定期"]
    b = [r["lead"] for r in data if r["group"] == "B 预标注" and r["phase"] == "稳定期"]
    if a and b:
        ma, mb = st.median(a), st.median(b)
        print(f"\n配对中位数：A {ma:.1f} s → B {mb:.1f} s，"
              f"降低 {(1 - mb / ma) * 100:.1f}%，提速 {ma / mb:.1f}×")
        box_a = sum(r["boxes"] for r in data if r["group"] == "A 纯手工" and r["phase"] == "稳定期")
        box_b = sum(r["boxes"] for r in data if r["group"] == "B 预标注" and r["phase"] == "稳定期")
        print(f"两组框数：A {box_a} vs B {box_b}")

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        f.write("group,task,image,boxes,lead_s,per_box_s,phase,at\n")
        for r in data:
            f.write(f"{r['group']},{r['task']},{r['image']},{r['boxes']},"
                    f"{r['lead']},{r['per_box']},{r['phase']},{r['at']}\n")
    print("\n写入", OUT)
    if warm:
        print("学习期记录（不参与配对）：", ", ".join(f"task{r['task']} {r['lead']:.0f}s" for r in warm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
