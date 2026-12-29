#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_yolo.py —— 训练一个模型版本，并把「训练配置」留档
========================================================
三元组复现 = 数据集版本 + 训练配置 + 代码版本。
本文件负责其中的「训练配置」：每次训练都把超参写成 json 存进 runs 目录，
以后想复现某个模型，照着这份 json 重跑即可，不用回忆当时改了什么。

一个关键纪律：**只从 COCO 预训练的 yolov8n.pt 起步，绝不用实验3 训好的权重。**
因为实验3 的权重是在包含本作业锁定测试集的 581 张图上训出来的。
拿它当起点，等于测试集信息提前泄漏进模型，所有指标都会虚高——这是学术不端。

用法：
    py src/train_yolo.py --data dv0.1 --name m0_v0 --epochs 80 --imgsz 1280
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dv0.1", help="数据集版本号，对应 data/versions/<版本>")
    ap.add_argument("--name", default="m0_v0", help="模型版本名")
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    data_yaml = ROOT / "data/versions" / args.data / "data.yaml"
    if not data_yaml.exists():
        print(f"❌ 找不到 {data_yaml}")
        return 1

    out_dir = ROOT / "models" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "model_version": args.name,
        "data_version": args.data,
        "data_yaml": str(data_yaml.relative_to(ROOT)),
        "init_weights": args.weights,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr0": args.lr0,
        "seed": args.seed,
        "device": args.device,
        "code_commit": git_commit(),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "framework": "ultralytics",
    }
    (out_dir / "train_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(cfg, ensure_ascii=False, indent=2))

    from ultralytics import YOLO

    model = YOLO(str(ROOT / args.weights))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        seed=args.seed,
        device=args.device,
        project=str(out_dir),
        name="run",
        exist_ok=True,
        # 单类目标 + 小目标（一页 30 行），关掉会破坏小目标的增强
        mosaic=1.0,
        close_mosaic=10,
        degrees=8.0,        # 允许小角度旋转：真实手机拍摄有倾斜
        scale=0.4,
        translate=0.1,
        fliplr=0.0,         # 绝不左右翻转：算式左右换边后语义变了
        flipud=0.0,
        hsv_h=0.015, hsv_s=0.4, hsv_v=0.4,   # 光照差异是这批数据的主要变量
        verbose=True,
    )
    print(f"\n完成。权重在 {out_dir / 'run/weights/best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
