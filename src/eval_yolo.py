#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_yolo.py —— 在「锁定测试集」上打分，并写一行进化账本
========================================================
这是第 4 项（30 分）的度量入口。它做四件事：

  1. 评估前校验测试集指纹（sha256），证明确实没被换过、没被污染
  2. 在 58 张封存图上算 mAP@0.5 与 mAP@0.5:0.95
  3. 单独测时延（P50/P95）和模型体积 —— 这两项是产品视角的指标
  4. 追加一行到 data/ledger.csv（进化账本）

为什么要单独测时延、而不直接用框架报的 inference time：
  框架报的是「纯前向」耗时。真实体验还包含预处理（缩放到 imgsz）和后处理（NMS），
  而且用户关心的是「最差那几次有多慢」。所以要按 P95 报，而不是平均值。

用法：
    py src/eval_yolo.py --weights models/m0_v0/run/weights/best.pt --tag m0 --data dv0.1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOCKED = ROOT / "data/test_locked"
LEDGER = ROOT / "data/ledger.csv"

LEDGER_FIELDS = [
    "round", "model_version", "data_version", "init_weights", "train_images",
    "train_boxes", "mAP50", "mAP50_95", "precision", "recall",
    "latency_p50_ms", "latency_p95_ms", "size_mb", "n_eval_images",
    "code_commit", "evaluated_at", "note",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked() -> bool:
    """评估前校验：58 张图的指纹必须和封存时一致。"""
    man = json.loads((LOCKED / "hash_manifest.json").read_text(encoding="utf-8"))
    bad = []
    for e in man["entries"]:
        p = LOCKED / "images" / e["file"]
        if not p.exists() or sha256(p) != e["sha256"]:
            bad.append(e["file"])
    n_now = len(list((LOCKED / "images").glob("*")))
    print(f"测试集校验：{man['n_images']} 张应有，现在 {n_now} 张，指纹不符 {len(bad)} 个")
    if bad:
        print("  ❌ 以下文件被改动过：", bad[:5])
    return not bad and n_now == man["n_images"]


def build_test_yaml() -> Path:
    """为本次评估临时生成一份 data.yaml（图片清单用绝对路径，避免相对路径踩空）。"""
    imgs = sorted((LOCKED / "images").iterdir())
    list_file = LOCKED / "eval_list.txt"
    list_file.write_text("\n".join(p.as_posix() for p in imgs) + "\n", encoding="utf-8")
    yml = LOCKED / "eval_data.yaml"
    yml.write_text(
        f"path: {LOCKED.as_posix()}\ntrain: eval_list.txt\nval: eval_list.txt\n"
        f"names:\n  0: formula_row\n", encoding="utf-8")
    return yml


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True, help="模型版本名，如 m0 / m1")
    ap.add_argument("--data", default="", help="训练所用数据集版本")
    ap.add_argument("--round", default="R0")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    if not verify_locked():
        print("❌ 测试集完整性校验失败，拒绝评估")
        return 1

    from ultralytics import YOLO

    w = ROOT / args.weights
    model = YOLO(str(w))
    yml = build_test_yaml()

    print("开始评估…")
    m = model.val(data=str(yml), imgsz=args.imgsz, device=args.device,
                  project=str(ROOT / "models" / args.tag), name="eval",
                  exist_ok=True, plots=True, verbose=False)

    res = {
        "mAP50": float(m.box.map50),
        "mAP50_95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
    }

    # ---- 时延：逐张推理，测端到端耗时（含预处理与 NMS）----
    imgs = sorted((LOCKED / "images").iterdir())
    # 先跑 3 张热身，避免第一张的显存分配时间混进统计
    for p in imgs[:3]:
        model.predict(str(p), imgsz=args.imgsz, device=args.device, verbose=False)
    lat = []
    for p in imgs:
        t0 = time.perf_counter()
        model.predict(str(p), imgsz=args.imgsz, device=args.device, verbose=False)
        lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)

    size_mb = w.stat().st_size / 1024 / 1024
    train_info = {}
    cfg_path = ROOT / "models" / args.tag / "train_config.json"
    if cfg_path.exists():
        train_info = json.loads(cfg_path.read_text(encoding="utf-8"))

    row = {
        "round": args.round,
        "model_version": args.tag,
        "data_version": args.data or train_info.get("data_version", ""),
        "init_weights": train_info.get("init_weights", ""),
        "train_images": "", "train_boxes": "",
        "mAP50": round(res["mAP50"], 4),
        "mAP50_95": round(res["mAP50_95"], 4),
        "precision": round(res["precision"], 4),
        "recall": round(res["recall"], 4),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 1),
        "size_mb": round(size_mb, 2),
        "n_eval_images": len(imgs),
        "code_commit": git_commit(),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": args.note,
    }

    # 训练集规模从数据集版本里读，让账本自己能解释自己
    # 兼容两种写法：早期版本用 counts，dv2.0 起用 totals。
    # 两者都没有时退回读 manifest.csv —— 账本不能因为元信息缺字段就写不进去。
    if args.data:
        vdir = ROOT / "data/versions" / args.data
        vj = vdir / "version.json"
        stat = None
        if vj.exists():
            v = json.loads(vj.read_text(encoding="utf-8"))
            stat = v.get("counts") or v.get("totals")
        if not stat:
            man = vdir / "manifest.csv"
            if man.exists():
                with open(man, encoding="utf-8-sig", newline="") as mf:
                    mrows = list(csv.DictReader(mf))
                stat = {"images": len(mrows),
                        "boxes": sum(int(r["boxes"]) for r in mrows)}
        if stat:
            row["train_images"] = stat["images"]
            row["train_boxes"] = stat["boxes"]

    new_file = not LEDGER.exists()
    with open(LEDGER, "a", encoding="utf-8-sig", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if new_file:
            wtr.writeheader()
        wtr.writerow(row)

    print("\n" + "=" * 56)
    print(f"  {args.tag} 在锁定测试集（{len(imgs)} 张）上的成绩")
    print("=" * 56)
    print(f"  mAP@0.5      : {row['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95 : {row['mAP50_95']:.4f}")
    print(f"  Precision    : {row['precision']:.4f}")
    print(f"  Recall       : {row['recall']:.4f}")
    print(f"  时延 P50/P95 : {row['latency_p50_ms']} / {row['latency_p95_ms']} ms")
    print(f"  模型体积     : {row['size_mb']} MB")
    print(f"\n已记入账本：{LEDGER.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
