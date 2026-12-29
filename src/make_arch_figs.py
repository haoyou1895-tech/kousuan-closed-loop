"""
生成报告用的架构图与数据流图。

为什么要单独写一个脚本而不是画完截图存进去：
    架构图会随项目演进而改（比如后面加 OCR 分支、加轻量化）。
    只要图是代码生成的，改一行参数就能重出，不用重新手绘。
    这本身也是"可复现"的一部分——报告里的每张图都有出处。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[1] / "报告" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#2C2C2A"
MUTED = "#5F5E5A"
GRID = "#D3D1C7"


def box(ax, x, y, w, h, fill, stroke, title, sub, title_size=10.5):
    """画一个环节框：标题一行 + 说明一行。"""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.55,rounding_size=1.2",
            facecolor=fill, edgecolor=stroke, linewidth=1.1, zorder=3,
        )
    )
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
            fontsize=title_size, color=stroke, fontweight="bold", zorder=4)
    ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center",
            fontsize=8.6, color=INK, zorder=4)


def arrow(ax, x1, y1, x2, y2, color=MUTED, style="-|>", ls="-", lw=1.3, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style, mutation_scale=13,
            color=color, linewidth=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", zorder=2,
        )
    )


def save(fig, name):
    """先写临时文件再替换。

    Windows 下直接覆盖同名 PNG 偶尔会撞上 Defender 的扫描锁（PermissionError），
    写临时文件 + os.replace 能绕开这个瞬时占用，也是更安全的写法：
    替换是原子的，不会留下半张图。
    """
    import os

    target = OUT / name
    tmp = OUT / (name.replace(".png", "._tmp.png"))
    fig.savefig(tmp, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    try:
        os.replace(tmp, target)
    except PermissionError:
        if tmp.exists():
            tmp.unlink()
        raise SystemExit(f"{target.name} 正被其他程序占用（可能是 Word 或看图工具），请关闭后重跑")
    print("saved", target)


# ---------------------------------------------------------------- 图 0-A 闭环架构
def fig_architecture():
    fig, ax = plt.subplots(figsize=(11.6, 5.6))
    ax.set_xlim(0, 116)
    ax.set_ylim(0, 56)
    ax.axis("off")

    # 颜色按角色分类，不按完成度——架构图不该有评价色彩
    DATA, DATA_S = "#EAF3DE", "#3B6D11"      # 数据侧
    MODEL, MODEL_S = "#E6F1FB", "#185FA5"    # 模型侧
    SVC, SVC_S = "#FBEAF0", "#993556"        # 服务侧

    stages = [
        ("① 冷启动", "≤30 张，全手工标注", DATA, DATA_S,
         "产出 dv0.1（1078 框）", "依托：Label Studio 人工标注"),
        ("② 预标注", "模型先画，人只改错", DATA, DATA_S,
         "产出 修正记录（删补拖）", "依托：预测后端 HTTP API"),
        ("③ 数据资产化", "快照 + 清单 + 指纹", DATA, DATA_S,
         "产出 version.json + sha256", "依托：export_dataset.py"),
        ("④ 进化与归因", "训练 · 评估 · 准入 · 归因", MODEL, MODEL_S,
         "产出 best.pt + 台账一行", "依托：ultralytics + eval_yolo"),
        ("⑤ 上线与回流", "接口 · 前端 · 反馈回流", SVC, SVC_S,
         "产出 回流队列 + 统计", "依托：FastAPI + reflow.py"),
    ]

    x0, w, gap, top = 2.0, 18.5, 4.0, 30.0
    h = 15.0
    span = 5 * w + 4 * gap
    for i, (title, sub, fill, stroke, prod, dep) in enumerate(stages):
        x = x0 + i * (w + gap)
        box(ax, x, top, w, h, fill, stroke, title, sub)
        ax.text(x + w / 2, top - 4.4, prod, ha="center", va="center",
                fontsize=8.2, color=INK)
        ax.text(x + w / 2, top - 7.8, dep, ha="center", va="center",
                fontsize=7.8, color=MUTED, style="italic")
        if i < 4:
            arrow(ax, x + w + 0.6, top + h / 2, x + w + gap - 0.6, top + h / 2)

    # 回流虚线：贴框的左边缘走线，避免压住居中的"产出/依托"文字
    x5 = x0 + 4 * (w + gap) + w + 0.9
    x2 = x0 + 1 * (w + gap) - 0.9
    ax.plot([x5, x5], [top, 16.0], color=SVC_S, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.plot([x5, x2], [16.0, 16.0], color=SVC_S, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.add_patch(FancyArrowPatch((x2, 16.0), (x2, top - 0.8), arrowstyle="-|>",
                                 mutation_scale=13, color=SVC_S, lw=1.2, zorder=2))
    ax.text((x5 + x2) / 2 + 2, 13.4, "线上异常样本（原图 + 预测快照）回流为下一轮标注输入",
            ha="center", va="center", fontsize=8.6, color=SVC_S)

    # 数据契约带
    ax.add_patch(FancyBboxPatch((x0, 2.0), span, 6.6,
                                boxstyle="round,pad=0.5,rounding_size=1.0",
                                facecolor="#F1EFE8", edgecolor=GRID, linewidth=0.8, zorder=1))
    ax.text(x0 + span / 2, 7.0, "数据契约：贯穿 ③ → ④ → ⑤ 的引用链",
            ha="center", va="center", fontsize=9.2, color=INK, fontweight="bold")
    ax.text(x0 + span / 2, 4.0,
            "数据集版本（data/versions/dvX.Y/version.json，含 sha256 清单）  →  "
            "模型版本（models/<name>/train_config.json，含超参与 code_commit）  →  "
            "部署版本（台账 round 行，指向上两者）",
            ha="center", va="center", fontsize=7.4, color=MUTED)

    ax.text(x0, 52.6, "环节之间的连接是文件系统上的版本目录，不是隐式状态——"
                      "任一环节可单独重跑，不影响上下游已有产物",
            ha="left", va="center", fontsize=8.4, color=MUTED)

    fig.tight_layout(pad=0.4)
    save(fig, "fig0a_architecture.png")


# ---------------------------------------------------------------- 图 0-B 一次迭代的数据流
def fig_dataflow():
    fig, ax = plt.subplots(figsize=(11.6, 6.9))
    ax.set_xlim(0, 116)
    ax.set_ylim(0, 69)
    ax.axis("off")

    w, h = 25.0, 12.0
    xs = [2.0, 31.0, 60.0, 89.0]
    ys = [52.0, 35.0, 18.0]

    row1 = [
        ("上传图片", "练习册照片，手机拍摄"),
        ("模型推理", "YOLOv8n，P95 ≈ 210 ms"),
        ("展示检测框", "框 + 置信度 + 统计"),
        ("用户判定", "正确则结束 / 有误则回流"),
    ]
    # 注意：这一行是从右向左流动的，所以列表顺序与阅读顺序相反
    row2 = [
        ("版本快照", "新 dvX.Y，含 sha256"),
        ("人工改错", "删 / 补 / 拖，不重画"),
        ("标注队列", "待处理计数 +1"),
        ("回流判据", "框数变 · 类型名额 · 去重"),
    ]
    row3 = [
        ("训练", "80 epoch，seed 固定"),
        ("评估 + 门禁", "mAP · 召回 · P95 · 通过率"),
        ("上线", "切换 / 回滚"),
        ("闭环回到起点", "同一张图再问一次模型"),
    ]

    styles = [
        ("#E6F1FB", "#185FA5"),   # 蓝：用户与服务
        ("#FAEEDA", "#854F0B"),   # 橙：回流与标注
        ("#EAF3DE", "#3B6D11"),   # 绿：训练与上线
    ]

    for r, (row, (fill, stroke), y) in enumerate(zip([row1, row2, row3], styles, ys)):
        for c, (title, sub) in enumerate(row):
            x = xs[c]
            box(ax, x, y, w, h, fill, stroke, title, sub, title_size=10)

        if r == 0:
            for c in range(3):
                arrow(ax, xs[c] + w + 0.5, y + h / 2, xs[c + 1] - 0.5, y + h / 2)
            arrow(ax, xs[3] + w / 2, y - 0.6, xs[3] + w / 2, ys[1] + h + 0.6)
        elif r == 1:
            for c in range(3, 0, -1):
                arrow(ax, xs[c] - 0.5, y + h / 2, xs[c - 1] + w + 0.5, y + h / 2)
            arrow(ax, xs[0] + w / 2, y - 0.6, xs[0] + w / 2, ys[2] + h + 0.6)
        else:
            for c in range(3):
                arrow(ax, xs[c] + w + 0.5, y + h / 2, xs[c + 1] - 0.5, y + h / 2)
            ax.text(xs[3] + w / 2, y - 3.4, "若仍错，再次进入回流判据",
                    ha="center", va="center", fontsize=8.0, color="#3B6D11")

    # 阶段标注（左侧竖排文字）
    labels = [("用户侧 + 推理服务", ys[0] + h / 2, "#185FA5"),
              ("数据侧：回流与标注", ys[1] + h / 2, "#854F0B"),
              ("模型侧：训练与上线", ys[2] + h / 2, "#3B6D11")]
    for text, y, col in labels:
        ax.text(-0.6, y, text, ha="right", va="center", fontsize=8.2,
                color=col, rotation=90)

    ax.text(2, 66.5,
            "一次完整迭代：用户只做一个动作（判断框对不对），系统把这次判断变成下一版模型的训练输入",
            ha="left", va="center", fontsize=9.0, color=MUTED)

    fig.tight_layout(pad=0.4)
    save(fig, "fig0b_dataflow.png")


if __name__ == "__main__":
    fig_architecture()
    fig_dataflow()
