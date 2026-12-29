#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_dv2.py —— 生成 dv2.0：在 dv0.1 基础上并入「R2 随机增量 100 张」
=====================================================================
为什么父版本是 dv0.1，而不是 dv1.1
-----------------------------------
dv1.0 / dv1.1 那 8 张是为 A/B 对照实验**按难度刻意配对**挑的（tm_*_B），
构图、行距、页边留白都与主体数据不同（实测框高偏大 38%）。
把它们当父版本，会把这个分布偏移带进 R2，之后就说不清
"指标变化"是 100 张新数据的功劳，还是那 8 张异常样本的残留。

所以 dv2.0 走「干净基线 + 纯随机增量」：
    dv0.1 (30 张随机封存外的主体数据)
      └─ dv2.0 (130 张 = 30 + 100 张随机)
唯一变量就是数据，这才能做归因。

dv1.x 不删除，留在版本树里作为「一次失败迭代的证据」。

本版增量特征（来自 audit_edits.py 对 project 4 的逐框核对）：
    100 张图，模型预标注 3645 框 → 人工确认 3427 框
    删 242 个误检、补 24 个漏检、拖边 0
    人工介入 266 次 → 介入率 7.8%（纯手工为 100%）
    36 张零改动，41 张改 1~2 个

为什么介入率从 8 张时的 2.8% 涨到 7.8%：
    8 张是难度配对抽样，100 张是随机抽样。随机抽样里"拍到邻页"的图更多，
    而邻页恰是误检的绝对主因。7.8% 才是这个场景的真实介入率，
    2.8% 是被抽样方式压低的结果。这条要写进报告。

用法：
    py src/make_dv2.py --version dv2.0
    py src/make_dv2.py --version dv2.0 --parent dv0.1 --project 4
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ls_client import LSClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VERSIONS = ROOT / "data/versions"

# project 4 的任务号范围（b100_001 ~ b100_100 连续分配）
TASK_RANGE = range(45, 145)
IMG_DIR = ROOT / "data/b100/images"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def ls_to_yolo(res: dict) -> str:
    v = res["value"]
    x, y = v["x"] / 100.0, v["y"] / 100.0
    w, h = v["width"] / 100.0, v["height"] / 100.0
    cx, cy = x + w / 2, y + h / 2
    clamp = lambda t: max(0.0, min(1.0, t))  # noqa: E731
    return f"0 {clamp(cx):.6f} {clamp(cy):.6f} {clamp(w):.6f} {clamp(h):.6f}"


def read_manifest(p: Path) -> list[dict]:
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="dv2.0")
    ap.add_argument("--parent", default="dv0.1")
    ap.add_argument("--project", type=int, default=4, help="存放增量标注的 LS 项目号")
    args = ap.parse_args()

    out = VERSIONS / args.version
    src_ver = VERSIONS / args.parent
    if not src_ver.exists():
        print(f"[X] 父版本不存在：{src_ver}")
        return 1
    if out.exists():
        print(f"[X] 版本目录已存在：{out}\n    版本不可覆盖，这是纪律。")
        return 1

    for sub in ("images", "labels"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # ---------- 1. 继承父版本 ----------
    rows = []
    for r in read_manifest(src_ver / "manifest.csv"):
        f = r["file"]
        shutil.copy2(src_ver / "images" / f, out / "images" / f)
        shutil.copy2(src_ver / "labels" / f.replace(".jpg", ".txt"),
                     out / "labels" / f.replace(".jpg", ".txt"))
        rows.append({**r, "from_version": args.parent})
    n_parent = len(rows)
    n_parent_boxes = sum(int(r["boxes"]) for r in rows)
    print(f"继承 {args.parent}：{n_parent} 张 / {n_parent_boxes} 框")

    # ---------- 2. 并入 100 张随机增量 ----------
    ls = LSClient.from_env()
    added = n_added_boxes = 0
    skipped = []
    for tid in TASK_RANGE:
        try:
            task = ls.request("GET", f"/api/tasks/{tid}/")
        except Exception:  # noqa: BLE001
            skipped.append((tid, "取任务失败"))
            continue
        anns = [a for a in (task.get("annotations") or []) if not a.get("was_cancelled")]
        if not anns:
            skipped.append((tid, "无提交标注"))
            continue
        results = [r for r in anns[0]["result"] if r.get("type") == "rectanglelabels"]
        if not results:
            skipped.append((tid, "标注为空"))
            continue

        raw = task["data"]["image"].split("/")[-1]
        stem = raw.split("-", 1)[-1].replace(".jpg", "")  # 去掉 uuid 前缀
        src = IMG_DIR / f"{stem}.jpg"
        if not src.exists():
            skipped.append((tid, f"缺原图 {stem}"))
            continue

        lines = [ls_to_yolo(r) for r in results]
        shutil.copy2(src, out / "images" / f"{stem}.jpg")
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")
        rows.append({
            "file": f"{stem}.jpg",
            "boxes": str(len(lines)),
            "sha256": sha256(src)[:16],
            "source": "r2_prelabel_verified",
            "split": "train",
            "width": str(results[0].get("original_width", "")),
            "height": str(results[0].get("original_height", "")),
            "from_version": f"ls_task_{tid}",
        })
        added += 1
        n_added_boxes += len(lines)

    print(f"并入增量：{added} 张 / {n_added_boxes} 框")
    if skipped:
        print(f"  跳过 {len(skipped)} 个：" + ", ".join(f"{t}({r})" for t, r in skipped[:5]))

    # ---------- 3. 清单 ----------
    fields = ["file", "boxes", "sha256", "source", "split", "width", "height",
              "from_version"]
    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # val 划分沿用父版本 → 与 m0/m1 的对比口径完全一致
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

    # ---------- 4. 版本元信息 ----------
    meta = {
        "version": args.version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "parent": args.parent,
        "git_commit": git_commit(),
        "totals": {
            "images": len(rows),
            "boxes": sum(int(r["boxes"]) for r in rows),
            "train_images": len(train),
            "val_images": len(val),
        },
        "delta": {
            "images_added": added,
            "boxes_added": n_added_boxes,
            "sampling": "随机抽样（候选池 479 张，已剔除锁定测试集与已用图）",
            "source": "YOLOv8n m0_v0 预标注(conf=0.35) + 人工逐框确认",
            "pred_boxes": 3645,
            "confirmed_boxes": 3427,
            "deleted": 242,
            "added_by_human": 24,
            "dragged": 0,
            "human_actions": 266,
            "intervention_rate": 0.078,
        },
        "rationale": (
            "R1 失败的直接原因是：8 张增量只有 278 框，模型容量完全被原有 1078 框"
            "淹没，且那 8 张为难度配对抽样、构图与主体分布不一致。"
            "R2 改为纯随机抽样 100 张（+2349 框），使训练分布贴近评测分布，"
            "并把样本量提升到足以压过训练随机方差（实测 30 张时换种子波动 0.005）。"
            "同时这批标注口径统一为「邻页/页眉/页脚一律不框」，"
            "是第一次真正干净的边界负样本注入。"
        ),
        "known_limits": [
            "本批与训练集同源（同一练习册、同一学生、同一拍摄设备），介入率不可外推。",
            "032 号等暗光图存在系统性漏检（模型只画 21 框，人工补 16 框），"
            "说明召回对亮度敏感，需在分档评估中单独观察。",
        ],
    }
    (out / "version.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                      encoding="utf-8")

    print("-" * 64)
    print(f"{args.version} 就绪")
    print(f"  总计 {len(rows)} 张 / {sum(int(r['boxes']) for r in rows)} 框 "
          f"(train {len(train)} / val {len(val)})")
    print(f"  版本元信息 -> {out / 'version.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
