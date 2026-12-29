"""把某个任务的标注框画出来，边缘区的框用红色突出，用肉眼判断「这是不是邻页的题」。

为什么要单独做这个工具：
    坐标只能告诉一个框「在页面右侧」，不能告诉它「属于邻页」。
    判断邻页必须看图——邻页的算式会被纸边切断、或者与本体文字方向不一致。
    这一步只能人做，工具只负责把候选框挑出来。

用法：
  python src/annot_view.py --task 32
  python src/annot_view.py --task 32 --edge 0.85
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw  # noqa: E402

from ls_client import LSClient  # noqa: E402

CANDIDATE_DIRS = [
    ROOT / "data/timing/A/images",
    ROOT / "data/timing/B/images",
    ROOT / "data/b100/images",
    ROOT / "data/coldstart/images",
    ROOT / "data/raw/images/train",
    ROOT / "data/raw/images/val",
]


def find_image(stem: str) -> Path | None:
    for d in CANDIDATE_DIRS:
        p = d / f"{stem}.jpg"
        if p.exists():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--edge", type=float, default=0.88,
                    help="中心点超出这个比例就算「贴边候选」")
    ap.add_argument("--out", default="reports/edge_check")
    args = ap.parse_args()

    ls = LSClient.from_env()
    d = ls.request("GET", f"/api/tasks/{args.task}/")
    anns = [a for a in (d.get("annotations") or []) if not a.get("was_cancelled")]
    if not anns:
        print("没有提交标注")
        return 1
    results = [r for r in anns[0]["result"] if r.get("type") == "rectanglelabels"]

    raw = d["data"]["image"].split("/")[-1]
    m = re.search(r"(tm_\d+_[AB]|b100_\d+|cs_\d+)", raw)
    stem = m.group(1) if m else raw.rsplit(".", 1)[0]
    img = find_image(stem)
    if not img:
        print(f"找不到原图：{stem}")
        return 1

    im = Image.open(img).convert("RGB")
    W, H = im.size
    dr = ImageDraw.Draw(im)
    lw = max(2, W // 450)

    n_edge = 0
    for r in results:
        v = r["value"]
        cx = (v["x"] + v["width"] / 2) / 100
        cy = (v["y"] + v["height"] / 2) / 100
        x1, y1 = v["x"] / 100 * W, v["y"] / 100 * H
        x2, y2 = (v["x"] + v["width"]) / 100 * W, (v["y"] + v["height"]) / 100 * H
        edge = (cx > args.edge or cx < 1 - args.edge
                or cy > args.edge or cy < 1 - args.edge)
        if edge:
            n_edge += 1
            dr.rectangle((x1, y1, x2, y2), outline=(230, 0, 0), width=lw + 1)
        else:
            dr.rectangle((x1, y1, x2, y2), outline=(0, 160, 0), width=lw)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stem}_annot.jpg"
    im.save(out, quality=88)

    print(f"{stem}  {W}x{H}")
    print(f"  总框 {len(results)}   贴边候选 {n_edge}   主体 {len(results) - n_edge}")
    print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
