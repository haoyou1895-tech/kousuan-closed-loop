"""
数据脱敏：把练习册照片的页眉/页脚区域做不可逆模糊。

为什么需要这一步
    这批照片是小学口算练习册，页眉印有"姓名 / 班级 / 完成时间"，
    页脚印有"家长签字"。当前样本里这些栏位基本是空白的，
    也没有出现真实姓名——但"没填写"不等于"可以不管"：
    一旦后续补拍的照片填了名字，这份数据集就不能再对外提供。

做法
    只模糊上下各一条带，不动正文。正文区是模型要学的，模糊会毁掉标注；
    页眉页脚本来就不该有框（它们是"邻页暴露"这一类误检的来源），模糊掉没有损失。

用法
    py src/mask_pii.py --src data/versions/dv3.0/images --dst data/masked/dv3.0 --demo 3
    --demo N 会额外产出 N 组"原图/脱敏后"对比图，存到 reports/pii_demo/ 作为存证。
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

TOP_RATIO = 0.10     # 页眉：姓名、班级、完成时间
BOT_RATIO = 0.10     # 页脚：家长签字、页码


def blur_band(img: np.ndarray, y1: int, y2: int) -> None:
    """对 [y1, y2) 横向条带做强高斯模糊，原地修改。

    核大小随图像宽度缩放（取宽度的 1/8 并强制为奇数），
    保证不同分辨率的照片模糊程度一致——否则大图看着清楚、小图糊成一团。
    """
    if y2 <= y1:
        return
    band = img[y1:y2]
    k = max(15, int(img.shape[1] / 8) | 1)
    img[y1:y2] = cv2.GaussianBlur(band, (k, k), 0)


def mask_one(src: Path, dst: Path) -> bool:
    img = cv2.imread(str(src))
    if img is None:
        return False
    h = img.shape[0]
    blur_band(img, 0, int(h * TOP_RATIO))
    blur_band(img, int(h * (1 - BOT_RATIO)), h)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return True


def make_demo(src: Path, out_dir: Path, n: int) -> None:
    """产出前后对比图：只截上下两条带，不把整页放进报告。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.jpg"))[:n]
    strips = []
    for f in files:
        raw = cv2.imread(str(f))
        if raw is None:
            continue
        h, w = raw.shape[:2]
        m = raw.copy()
        blur_band(m, 0, int(h * TOP_RATIO))
        blur_band(m, int(h * (1 - BOT_RATIO)), h)

        top = np.hstack([raw[: int(h * TOP_RATIO)], m[: int(h * TOP_RATIO)]])
        bot = np.hstack([raw[int(h * (1 - BOT_RATIO)):], m[int(h * (1 - BOT_RATIO)):]])
        both = np.vstack([top, bot])
        scale = 1100 / both.shape[1]
        both = cv2.resize(both, (1100, int(both.shape[0] * scale)))
        cv2.putText(both, f"{f.stem}   left=raw  right=masked", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        strips.append(both)
    if strips:
        grid = np.vstack(strips)
        p = out_dir / "pii_before_after.png"
        cv2.imwrite(str(p), grid)
        print("对比图:", p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/versions/dv3.0/images")
    ap.add_argument("--dst", default="data/masked/dv3.0")
    ap.add_argument("--demo", type=int, default=0, help="生成 N 组前后对比图作为存证")
    args = ap.parse_args()

    src = ROOT / args.src
    dst = ROOT / args.dst
    if dst.exists():
        shutil.rmtree(dst)  # 重跑时清空，避免新旧混在一起
    dst.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    for f in sorted(src.glob("*.jpg")):
        if mask_one(f, dst / f.name):
            n_ok += 1
    print(f"脱敏完成：{n_ok} 张 -> {dst}")

    if args.demo:
        make_demo(src, ROOT / "reports" / "pii_demo", args.demo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
