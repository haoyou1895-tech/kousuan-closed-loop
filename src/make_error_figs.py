"""
报告用图：错误类型分布 + 精度-时延权衡。

两张图分别对应考核第 4 项"配合错误类型分布、精度-时延权衡等定量图表"。

第一张图要回答的问题：模型到底错在哪儿，以及 R1 为什么反而变差。
第二张图要回答的问题：不同版本模型在"准"和"快"之间各自处在什么位置。
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
FP = ROOT / "reports" / "fp_analysis"
OUT = ROOT / "报告" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#2C2C2A"
MUTED = "#5F5E5A"
GRID = "#D3D1C7"

BANDS = ["right_edge", "left_edge", "inner", "top_band", "bottom_band"]
BAND_CN = {"right_edge": "右边缘（邻页）", "left_edge": "左边缘（邻页）",
           "inner": "正文内部", "top_band": "上边缘", "bottom_band": "下边缘"}
BAND_C = {"right_edge": "#791F1F", "left_edge": "#A32D2D", "inner": "#D85A30",
          "top_band": "#EF9F27", "bottom_band": "#FAC775"}


def save(fig, name):
    import os

    tmp = OUT / name.replace(".png", "._tmp.png")
    fig.savefig(tmp, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    os.replace(tmp, OUT / name)
    print("saved", OUT / name)


def count_bands(tag):
    p = FP / f"fp_detail_{tag}.csv"
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    c = {b: 0 for b in BANDS}
    for r in rows:
        c[r["band"]] = c.get(r["band"], 0) + 1
    return c, len(rows)


def fp_per_image(tag):
    p = FP / f"per_image_{tag}.csv"
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    return [int(r["fp"]) for r in rows]


def fig_error_types():
    models = [("m0_v0", "R0 基线", "30 张"), ("m1_v1", "R1 失败", "38 张"), ("m2_v2_s43", "R2 成功", "130 张")]
    stats = [(m[1], m[2]) + count_bands(m[0]) for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1),
                             gridspec_kw={"width_ratios": [1.2, 1]})

    # ---------------- 左：误检按位置堆叠
    ax = axes[0]
    x = np.arange(len(stats))
    bottom = np.zeros(len(stats))
    for b in BANDS:
        vals = np.array([s[2][b] if len(s) > 2 else 0 for s in stats], dtype=float)
        ax.bar(x, vals, 0.52, bottom=bottom, color=BAND_C[b],
               edgecolor="white", linewidth=1.0, label=BAND_CN[b], zorder=3)
        for i, (v, bt) in enumerate(zip(vals, bottom)):
            if v >= 12:
                ax.text(i, bt + v / 2, f"{int(v)}", ha="center", va="center",
                        fontsize=8.2, color="white" if b in ("right_edge", "left_edge", "inner") else INK)
        bottom += vals

    for i, s in enumerate(stats):
        ax.text(i, bottom[i] + 6, f"共 {s[3]} 个", ha="center", va="bottom",
                fontsize=9.5, color=INK, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s[0]}\n{s[1]}" for s in stats], fontsize=9.0)
    ax.set_ylabel("误检框数（58 张锁定测试集）", fontsize=9.5)
    ax.set_title("① 误检按页面位置拆分：六成来自左右边缘", fontsize=11, pad=9)
    ax.set_ylim(0, max(bottom) * 1.42)
    ax.grid(axis="y", color=GRID, lw=.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.8, frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.2)

    # ---------------- 右：每图误检数分布
    ax = axes[1]
    bins = [(0, 0, "0 个"), (1, 2, "1~2 个"), (3, 5, "3~5 个"), (6, 999, "6 个以上")]
    tags = [("m0_v0", "#888780", "R0 基线"), ("m2_v2_s43", "#185FA5", "R2 成功")]
    width = 0.36
    for k, (tag, color, label) in enumerate(tags):
        vals = fp_per_image(tag)
        n = len(vals)
        heights = [sum(1 for v in vals if lo <= v <= hi) / n * 100 for lo, hi, _ in bins]
        xs = np.arange(len(bins)) + (k - 0.5) * width
        bars = ax.bar(xs, heights, width, color=color, alpha=.9, label=label, zorder=3)
        for b, h in zip(bars, heights):
            ax.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=8.4, color=INK)

    ax.set_xticks(np.arange(len(bins)))
    ax.set_xticklabels([b[2] for b in bins], fontsize=9)
    ax.set_ylabel("图占比", fontsize=9.5)
    ax.set_ylim(0, 88)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0, is_latex=False))
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0", "20", "40", "60", "80"])
    ax.set_title("② 单张图上的误检个数：R2 把「零误检」从 29% 推到 57%", fontsize=11, pad=9)
    ax.grid(axis="y", color=GRID, lw=.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8.4, frameon=False, loc="upper right")

    fig.tight_layout(pad=1.1)
    save(fig, "fig3_error_types.png")


def fig_tradeoff():
    """精度-时延-体积三维权衡。数据来自台账 + 量化结果。"""
    rows = list(csv.DictReader(open(ROOT / "data" / "ledger.csv", encoding="utf-8-sig")))
    seen = {}
    for r in rows:
        name = r["model_version"]
        if name in seen:
            continue
        try:
            seen[name] = dict(
                name=name, rnd=r["round"],
                m50=float(r["mAP50"]),
                p95=float(r["latency_p95_ms"]),
                size=float(r["size_mb"]),
            )
        except (ValueError, KeyError):
            continue

    pts = list(seen.values())
    for p in pts:
        p["kind"] = "pt"

    # 量化结果（如果跑过）
    qp = ROOT / "reports" / "quantize_m2_v2_s43.json"
    qpts = []
    if qp.exists():
        for q in json.loads(qp.read_text(encoding="utf-8")):
            if "ONNX" in q["阶段"]:
                qpts.append(dict(name=q["阶段"], m50=q["mAP@0.5"],
                                 p95=q["P95(ms)"], size=q["体积(MB)"], kind="onnx"))

    fig, ax = plt.subplots(figsize=(9.6, 4.6))

    # 九到十个版本点挤在很窄的区间里，全标会互相压住。
    # 只标代表版本，其余点保留在图里（图注说明每个点是一个模型版本）。
    LABEL = {"m0_v0": (0, 15), "m1_v2": (0, -20), "m2_v2_s43": (0, 15),
             "m2_v2_s42": (0, 15), "m3_v3_s43": (0, -20)}
    for p in pts:
        c = "#888780" if p["rnd"].startswith("R0") else ("#D85A30" if p["rnd"] in ("R1", "R1b") else "#185FA5")
        ax.scatter(p["p95"], p["m50"], s=p["size"] * 55, color=c, alpha=.8,
                   edgecolor="white", linewidth=1.2, zorder=3)
        if p["name"] in LABEL:
            ax.annotate(p["name"], (p["p95"], p["m50"]), textcoords="offset points",
                        xytext=LABEL[p["name"]], ha="center", fontsize=7.8, color=MUTED)

    for p in qpts:
        ax.scatter(p["p95"], p["m50"], s=p["size"] * 55, color="#3B6D11", alpha=.9,
                   marker="D", edgecolor="white", linewidth=1.2, zorder=4)
        ax.annotate(p["name"], (p["p95"], p["m50"]), textcoords="offset points",
                    xytext=(0, -18), ha="center", fontsize=7.6, color="#3B6D11")

    ax.set_xlabel("推理 P95 时延（ms，CPU）", fontsize=9.5)
    ax.set_ylabel("mAP@0.5", fontsize=9.5)
    ax.set_title("精度-时延-体积权衡：所有版本的 mAP 挤在同一水平线上", fontsize=11, pad=10)
    ax.grid(color=GRID, lw=.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    if pts:
        ymin = min(p["m50"] for p in pts + qpts if p["m50"]) - 0.004
        ymax = max(p["m50"] for p in pts + qpts if p["m50"]) + 0.004
        ax.set_ylim(ymin, ymax)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", ls="", color="#888780", markersize=8, label="R0 基线"),
        Line2D([], [], marker="o", ls="", color="#D85A30", markersize=8, label="R1（失败）"),
        Line2D([], [], marker="o", ls="", color="#185FA5", markersize=8, label="R2 / R3"),
        Line2D([], [], marker="D", ls="", color="#3B6D11", markersize=8, label="ONNX 轻量化"),
    ]
    ax.legend(handles=handles, fontsize=8.2, frameon=False, ncol=4, loc="lower right")
    ax.text(0.01, 0.02, "点面积 = 模型体积（MB）", transform=ax.transAxes,
            fontsize=8.0, color=MUTED)

    fig.tight_layout(pad=0.8)
    save(fig, "fig4_tradeoff.png")


if __name__ == "__main__":
    fig_error_types()
    fig_tradeoff()
