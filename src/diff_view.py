"""把「模型预标注」和「用户最终提交」画在同一张图上，用肉眼核对差异。

颜色约定：
  绿色实线 = 用户保留了模型画的框（两边都有且基本重合）
  红色实线 = 模型画了、用户删掉的框（模型多画的）
  蓝色实线 = 用户自己补画的框（模型漏掉的）

用法：
  python src/diff_view.py --project 4 --task 136
  python src/diff_view.py --project 4 --task 136 --out reports/diff
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw  # noqa: E402

from ls_client import LSClient  # noqa: E402

IMG_DIRS = {
    4: ROOT / "data/b100/images",
    3: ROOT / "data/timing/B/images",
    2: ROOT / "data/timing/A/images",
}


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def to_abs(r, W, H):
    v = r["value"]
    x1 = v["x"] / 100 * W
    y1 = v["y"] / 100 * H
    x2 = (v["x"] + v["width"]) / 100 * W
    y2 = (v["y"] + v["height"]) / 100 * H
    return (x1, y1, x2, y2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=int, required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--out", default="reports/diff")
    ap.add_argument("--iou", type=float, default=0.5, help="判定「同一个框」的重叠门槛")
    args = ap.parse_args()

    ls = LSClient.from_env()
    d = ls.request("GET", f"/api/tasks/{args.task}/")
    preds = d.get("predictions") or []
    anns = [a for a in (d.get("annotations") or []) if not a.get("was_cancelled")]
    if not preds or not anns:
        print("缺预标注或提交，跳过")
        return 1

    # LS 上传时文件名会带 uuid 前缀（形如 6051b4a8-b100_092.jpg），
    # 本地目录里只有 b100_092.jpg，所以要按 key 反查。
    import re

    raw = d["data"]["image"].split("/")[-1]
    m = re.search(r"(b100_\d+|tm_\d+_[AB]|cs_\d+)", raw)
    fname = f"{m.group(1)}.jpg" if m else raw
    img_dir = IMG_DIRS.get(args.project)
    img = img_dir / fname
    if not img.exists():
        print(f"缺图 {img}")
        return 1

    im = Image.open(img).convert("RGB")
    W, H = im.size
    p_boxes = [to_abs(r, W, H) for r in (preds[0].get("result") or [])]
    a_boxes = [to_abs(r, W, H) for r in (anns[0].get("result") or [])]

    kept, deleted = [], []
    used = set()
    for pb in p_boxes:
        best, bi = 0.0, -1
        for i, ab in enumerate(a_boxes):
            if i in used:
                continue
            v = iou(pb, ab)
            if v > best:
                best, bi = v, i
        if best >= args.iou:
            used.add(bi)
            kept.append(pb)
        else:
            deleted.append(pb)
    added = [ab for i, ab in enumerate(a_boxes) if i not in used]

    dr = ImageDraw.Draw(im)
    lw = max(2, W // 500)
    for b in kept:
        dr.rectangle(b, outline=(0, 170, 0), width=lw)
    for b in deleted:
        dr.rectangle(b, outline=(230, 0, 0), width=lw + 1)
    for b in added:
        dr.rectangle(b, outline=(0, 90, 235), width=lw + 1)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{fname.replace('.jpg', '')}_diff.jpg"
    im.save(out, quality=88)

    print(f"{fname}  {W}x{H}")
    print(f"  模型 {len(p_boxes)} 框 → 提交 {len(a_boxes)} 框")
    print(f"  保留(绿) {len(kept)}   删掉(红) {len(deleted)}   补画(蓝) {len(added)}")
    print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
