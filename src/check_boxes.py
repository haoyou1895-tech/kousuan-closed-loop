#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_boxes.py —— 肉眼核对：人工框（绿）vs 模型框（红）叠在同一张图上
=====================================================================
为什么必须做这一步：

  44.3% 这个数字如果建立在坐标换算错误上，那就是假数据，
  而且是最难发现的那种错——数字看上去"挺合理"。

  检验办法只有一个：把两种框画在同一张图上用眼睛看。
  如果绿框和红框基本重合、只是边缘有小偏差 → 数字可信。
  如果红框整体偏移半个框、或者跑到别的行上 → 换算公式错了。

用法：
    py src/check_boxes.py --task 31
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ls_client import LSClient  # noqa: E402
from prelabel import gt_boxes, run_model, iou, IMG_DIR, TASK_RE, task_meta  # noqa: E402

OUT = ROOT / "reports/box_check"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=31)
    ap.add_argument("--conf", type=float, default=0.20)
    args = ap.parse_args()

    from PIL import Image, ImageDraw
    from ultralytics import YOLO

    ls = LSClient.from_env()
    detail = task_meta(ls, args.task)
    key = TASK_RE.search(detail["data"]["image"]).group(1)
    img_path = IMG_DIR / f"{key}.jpg"

    gts = gt_boxes(detail)
    model = YOLO(str(ROOT / "models/m0_v0/run/weights/best.pt"))
    preds = run_model(model, img_path, args.conf)

    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)

    for g in gts:
        d.rectangle([g[0] * W, g[1] * H, g[2] * W, g[3] * H],
                    outline=(0, 170, 90), width=max(2, W // 400))
    for p in preds:
        d.rectangle([p[0] * W, p[1] * H, p[2] * W, p[3] * H],
                    outline=(220, 40, 40), width=max(2, W // 400))

    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{key}_overlay.jpg"
    im.save(dst, quality=88)

    print(f"图 {key}  尺寸 {W}x{H}  人工框 {len(gts)}  模型框 {len(preds)}")
    print(f"叠加图已存：{dst}")

    # IoU 分布：真值框视角，每个框的最好匹配 IoU 是多少
    tmp = []
    for g in gts:
        best = max((iou(p, g) for p in preds), default=0.0)
        tmp.append(best)
    tmp.sort()
    if tmp:
        n = len(tmp)
        print(f"IoU(每个真值框的最好匹配) 中位数={tmp[n//2]:.3f} "
              f"最小={tmp[0]:.3f} 最大={tmp[-1]:.3f}")
        for lo in (0.45, 0.55, 0.65, 0.70, 0.80):
            print(f"  ≥{lo:.2f}: {sum(1 for v in tmp if v >= lo)}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
