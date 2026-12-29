"""用当前线上模型扫一遍未用过的图，按「可疑度」排序，挑出最值得人工过一遍的。

为什么要这么做（而不是随机抽 100 张）：
    R2 已经证明 mAP 饱和了 —— 随机堆数据，指标不动。
    真正还能改的只有一类错误：模型不认页面边界。
    所以这一轮要挑的是「模型最可能画错边界」的图，让人的每一次操作
    都花在刀刃上。这在工业界叫主动学习（active learning）。

可疑度怎么算（三项加权）：
    1. 极边框    框的中心贴在页面最外圈（cy>0.92 / cy<0.08 / cx>0.93 / cx<0.07）
                 —— 这些位置正常算式不该出现，出现了多半是页码/邻页/裁切行
    2. 碎条框    框高不到同图中位数的 55%
                 —— 半截行、被纸边切断
    3. 低分框    置信度 < 0.45 的框个数
                 —— 模型自己也不确定的
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/m2_v2_s43/run/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--src", default="data/raw/images")
    ap.add_argument("--exclude-from", nargs="*", default=[])
    ap.add_argument("--out", default="reports/active_scan.csv")
    args = ap.parse_args()

    from ultralytics import YOLO

    used: set[str] = set()
    for path in args.exclude_from:
        p = ROOT / path
        if not p.exists():
            continue
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                for key in ("source_file", "src_file", "origin", "file"):
                    if r.get(key):
                        used.add(r[key])

    pool: list[Path] = []
    for split in ("train", "val"):
        d = ROOT / args.src / split
        if d.is_dir():
            pool += [p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                     and p.name not in used]
    pool.sort()
    print(f"候选 {len(pool)} 张（已排除已用图 {len(used)} 个文件名）")

    model = YOLO(str(ROOT / args.weights))
    rows = []
    for i, p in enumerate(pool, 1):
        r = model(str(p), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        bs = r.boxes.xyxyn.tolist()
        sc = r.boxes.conf.tolist()
        if not bs:
            rows.append(dict(file=p.name, split=p.parent.name, n=0, edge=0,
                             sliver=0, lowconf=0, score=0.0))
            continue
        hs = [b[3] - b[1] for b in bs]
        med = st.median(hs)
        edge = sliver = low = 0
        for b, s in zip(bs, sc):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if cx > 0.93 or cx < 0.07 or cy > 0.92 or cy < 0.08:
                edge += 1
            if (b[3] - b[1]) < med * 0.55:
                sliver += 1
            if s < 0.45:
                low += 1
        score = edge * 3 + sliver * 2 + low * 1
        rows.append(dict(file=p.name, split=p.parent.name, n=len(bs), edge=edge,
                         sliver=sliver, lowconf=low, score=score))
        if i % 50 == 0:
            print(f"  {i}/{len(pool)} …")

    rows.sort(key=lambda r: (-r["score"], r["file"]))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "split", "n", "edge", "sliver", "lowconf", "score"])
        w.writeheader()
        w.writerows(rows)

    risky = [r for r in rows if r["score"] > 0]
    print(f"\n扫完 {len(rows)} 张：可疑 {len(risky)} 张，干净 {len(rows) - len(risky)} 张")
    print(f"排序清单 -> {out}")
    print("\n最可疑的 15 张：")
    print(f"{'文件':<16}{'框数':>5}{'极边':>5}{'碎条':>5}{'低分':>5}{'可疑分':>7}")
    for r in rows[:15]:
        print(f"{r['file']:<16}{r['n']:>5}{r['edge']:>5}{r['sliver']:>5}{r['lowconf']:>5}{r['score']:>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
