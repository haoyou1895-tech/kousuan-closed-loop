#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_report_figs.py —— 生成报告用的两张核心图
================================================
图 1：三个指标在四轮迭代中的表现，说明"mAP 已经不能用来做决策，换指标才看得见变化"。
图 2：R3 的选样判据体检，说明"位置判据 vs 置信度判据"的差距。

所有数据硬编码自 data/ledger.csv 与 reports/pass_rate.csv，
改数据时请同步改这里，避免图和表对不上。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "报告/figs"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1a1a1a"
GRID = "#e6e6e6"
GREY = "#9aa0a6"
BLUE = "#2f6fbe"
ORANGE = "#e07b39"
RED = "#c0392b"
GREEN = "#2e7d5b"

# ---------- 数据（58 张锁定测试集） ----------
ROUNDS = ["R0\n30 张", "R2\n130 张", "R3\n216 张"]
MAP50 = {"R0": [0.9819, 0.9825, 0.9772], "R2": [0.9818, 0.9856], "R3": [0.9799, 0.9684]}
PASS = {"R0": [0.2759], "R2": [0.5517], "R3": [0.4310, 0.5690]}
FP = {"R0": [167, 153, 232], "R2": [150, 117], "R3": [151, 134]}

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))

def strip(ax, data, keys, color, ylabel, title, fmt="{:.3f}", ylim=None):
    xs, ys = [], []
    for i, k in enumerate(keys):
        for v in data[k]:
            xs.append(i)
            ys.append(v)
    ax.scatter(xs, ys, s=52, color=color, alpha=.85, zorder=3, edgecolor="white", linewidth=.9)
    means = [sum(data[k]) / len(data[k]) for k in keys]
    ax.plot(range(len(keys)), means, color=color, lw=1.8, alpha=.45, zorder=2)
    for i, m in zip(range(len(keys)), means):
        ax.annotate(fmt.format(m), (i, m), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=11, color=INK)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(ROUNDS, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11.5, color=INK)
    ax.set_title(title, fontsize=13, color=INK, pad=10)
    ax.grid(axis="y", color=GRID, lw=.8, zorder=0)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    if ylim:
        ax.set_ylim(*ylim)

# 左：mAP@0.5（含基线种子噪声带）
strip(axes[0], MAP50, ["R0", "R2", "R3"], GREY, "mAP@0.5", "① mAP@0.5：看不出任何变化", fmt="{:.4f}")
baseline = MAP50["R0"]
lo, hi = min(baseline), max(baseline)
axes[0].axhspan(lo, hi, color=GREY, alpha=.13, zorder=1)
axes[0].set_ylim(0.964, 0.990)

# 右：一次通过率
strip(axes[1], PASS, ["R0", "R2", "R3"], BLUE, "一次通过率", "② 一次通过率：差异一目了然",
      fmt="{:.1%}", ylim=(0.18, 0.64))
axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))

fig.tight_layout(pad=1.4)
fig.savefig(OUT / "fig1_three_metrics.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- 图 2：判据体检 ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.1),
                                gridspec_kw={"width_ratios": [1.25, 1]})

rules = ["位置贴边\n（实际采用）", "置信度 < 0.65\n（事后发现）"]
prec = [39.2, 86.8]
rec = [94.6, 90.8]
x = [0, 1]
w = 0.34
b1 = ax1.bar([i - w / 2 for i in x], prec, w, color=RED, alpha=.85, label="精确率（标出来的是真错吗）")
b2 = ax1.bar([i + w / 2 for i in x], rec, w, color=BLUE, alpha=.85, label="召回率（真错漏了多少）")
for bars in (b1, b2):
    for b in bars:
        ax1.annotate(f"{b.get_height():.1f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                     textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10.5, color=INK)
ax1.set_xticks(x)
ax1.set_xticklabels(rules, fontsize=10.5)
ax1.set_ylim(0, 118)
ax1.tick_params(axis="y", labelsize=9.5)
ax1.set_ylabel("百分比", fontsize=10.5)
ax1.set_title("① 精确率（红）与召回率（蓝）", fontsize=12.5, pad=9)
ax1.grid(axis="y", color=GRID, lw=.8)
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

# 右：检查成本
cost = [2.42, 1.05]
bars = ax2.barh(["位置贴边", "置信度 < 0.65"], cost, height=.42, color=[RED, BLUE], alpha=.85)
for b in bars:
    ax2.annotate(f"{b.get_width():.2f} 个", (b.get_width(), b.get_y() + b.get_height() / 2),
                 textcoords="offset points", xytext=(6, 0), va="center", fontsize=11, color=INK)
ax2.set_xlim(0, 3.2)
ax2.tick_params(labelsize=10.5)
ax2.set_xlabel("每命中 1 个真错，人要核对几个框", fontsize=10.5)
ax2.set_title("② 标注成本（越低越好）", fontsize=12.5, pad=9)
ax2.grid(axis="x", color=GRID, lw=.8)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

fig.tight_layout(pad=1.4)
fig.savefig(OUT / "fig2_rule_audit.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

print("已生成：")
for f in sorted(OUT.glob("*.png")):
    print(f"  {f.relative_to(ROOT)}  {f.stat().st_size/1024:.0f} KB")
