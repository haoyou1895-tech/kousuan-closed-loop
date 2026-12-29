#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_dataset.py —— 从标注平台导出，生成一个「数据集版本快照」
================================================================
这是第 3 项（数据资产化，15 分）的核心动作。

它做四件事：
  1. 调 Label Studio 的导出 API 取回 JSON（不碰数据库，遵守"只走公开 API"）
  2. 把 LS 的百分比坐标转回 YOLO 归一化坐标，写成 txt
  3. 生成本版清单 manifest.csv：每张图的指纹、框数、来源、所属集合
  4. 写 version.json：这个版本由哪个项目、多少张、什么时候、哪次 git 提交产生

为什么版本要单独存一份目录、而不是直接改数据：
  因为「三元组复现」要求任一历史模型都能回去。如果每轮迭代都覆盖同一个目录，
  第 1 轮的模型就永远训不回来了。版本快照是复现的物理基础。

坐标换算（和第 2 项的导入正好相反）：
  Label Studio : x, y, width, height 均为 0~100 的百分比，左上角起点
  YOLO txt     : cx, cy, w, h 均为 0~1，中心点起点

用法：
    py src/export_dataset.py --version dv0.1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ls_client import LSClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC_IMAGES = ROOT / "data/coldstart/images"
VERSIONS = ROOT / "data/versions"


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
    """一个 LS result → 一行 YOLO 标注。"""
    v = res["value"]
    x, y = v["x"] / 100.0, v["y"] / 100.0
    w, h = v["width"] / 100.0, v["height"] / 100.0
    # 左上角 → 中心点
    cx, cy = x + w / 2, y + h / 2
    clamp = lambda t: max(0.0, min(1.0, t))  # noqa: E731
    return f"0 {clamp(cx):.6f} {clamp(cy):.6f} {clamp(w):.6f} {clamp(h):.6f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="dv0.1")
    ap.add_argument("--project", type=int, default=1)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = VERSIONS / args.version
    if out.exists() and (out / "manifest.csv").exists():
        print(f"版本目录已存在：{out}")
        print("如需重建，先手动删掉该目录（版本不可覆盖，这是纪律）")
        return 1

    ls = LSClient.from_env()
    print(f"从项目 {args.project} 导出…")
    raw = ls.request("GET", f"/api/projects/{args.project}/export?exportType=JSON",
                     raw=True, timeout=180)
    tasks = json.loads(raw.decode())
    print(f"  取回 {len(tasks)} 个任务")

    for sub in ("images", "labels"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for t in tasks:
        img_name = Path(t["data"]["image"]).name
        # 上传时文件名前缀是随机 uuid，真实编号在后面
        stem = img_name.split("-", 1)[-1].rsplit(".", 1)[0]
        src = SRC_IMAGES / f"{stem}.jpg"
        if not src.exists():
            print(f"  [!] 找不到原图 {src.name}")
            continue
        if not t.get("annotations"):
            print(f"  [!] {stem} 没有标注，跳过")
            continue

        results = t["annotations"][0]["result"]
        lines = [ls_to_yolo(r) for r in results if r.get("type") == "rectanglelabels"]
        if not lines:
            continue

        shutil.copy2(src, out / "images" / f"{stem}.jpg")
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        rows.append({
            "file": f"{stem}.jpg",
            "boxes": len(lines),
            "sha256": sha256(src)[:16],
            "source": "exp3_legacy",     # 存量标注资产
            "split": "",                  # 下面统一划分
            "width": results[0].get("original_width", ""),
            "height": results[0].get("original_height", ""),
        })

    # ---- 训练/验证划分（按文件随机，本批同一张纸只有一张照片，不存在同源泄漏）----
    rng = random.Random(args.seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_val = max(1, round(len(rows) * args.val_ratio))
    val_set = set(idx[:n_val])
    for i, r in enumerate(rows):
        r["split"] = "val" if i in val_set else "train"

    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    n_train = sum(1 for r in rows if r["split"] == "train")
    n_val_rows = len(rows) - n_train
    boxes = sum(r["boxes"] for r in rows)

    # ---- YOLO 训练用的 data.yaml ----
    # 不建 images/train、images/val 两层目录，改用两个 txt 清单列文件路径。
    # 理由：同一批图只存一份，避免拷贝出两份同名文件；以后加数据只改清单。
    (out / "train.txt").write_text(
        "\n".join(str((out / "images" / r["file"]).as_posix())
                  for r in rows if r["split"] == "train") + "\n", encoding="utf-8")
    (out / "val.txt").write_text(
        "\n".join(str((out / "images" / r["file"]).as_posix())
                  for r in rows if r["split"] == "val") + "\n", encoding="utf-8")

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\n"
        f"train: train.txt\nval: val.txt\n"
        f"names:\n  0: formula_row\n",
        encoding="utf-8")

    meta = {
        "version": args.version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": {"platform": "Label Studio", "project_id": args.project,
                   "export_api": "/api/projects/{id}/export?exportType=JSON"},
        "counts": {"images": len(rows), "train": n_train, "val": n_val_rows,
                   "boxes": boxes},
        "label_scheme": {"0": "formula_row"},
        "provenance": "exp3_legacy（实验3 存量人工标注）",
        "code_commit": git_commit(),
        "note": "本版为冷启动集，来源为存量标注资产，未经预标注环节",
    }
    (out / "version.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n已生成 {out}")
    print(f"  图像 {len(rows)} 张（train {n_train} / val {n_val_rows}），框 {boxes} 个")
    print(f"  代码版本 {meta['code_commit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
