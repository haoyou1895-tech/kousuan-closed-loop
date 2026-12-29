"""一次通过率：用户看一眼就点"框都正确"的图片占比。

为什么不只看 mAP：
    R2 已经证明 mAP 在本场景饱和了（0.98 上下，种子波动 0.005 比数据带来的
    差异还大）。原因是测试集有 1942 个框，绝大多数是清晰规整的印刷算式，
    几十个边缘误检被这个大分母稀释到看不见。

    但用户不是按 mAP 用产品的。用户打开一张图，要么一眼没问题（通过），
    要么得动手改（不通过）。这个二值结果才是产品体验的真实刻度，
    而且它不受分母大小影响 —— 一张图有错就是有错。

    因此这个脚本算三个数：
      1. 一次通过率    完全无错（既不漏也不多）的图占比   ← 主指标
      2. 每图需改动数  平均要动几个框                    ← 成本刻度
      3. 最差 20% 的图  尾部体验有多糟                    ← 风险刻度

匹配规则与训练/评估保持一致：贪心匹配，IoU >= 0.5 视为同一目标。
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


def load_gt(label: Path) -> list[tuple[float, float, float, float]]:
    out = []
    if not label.exists():
        return out
    for line in label.read_text(encoding="utf-8").splitlines():
        s = line.split()
        if len(s) < 5:
            continue
        _, cx, cy, w, h = s[:5]
        cx, cy, w, h = map(float, (cx, cy, w, h))
        out.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--iou-hit", type=float, default=0.5)
    ap.add_argument("--out", default="reports/pass_rate.csv")
    args = ap.parse_args()

    from ultralytics import YOLO

    test_dir = ROOT / "data/test_locked"
    imgs = sorted(p for p in (test_dir / "images").iterdir()
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    print(f"锁定测试集：{len(imgs)} 张")

    model = YOLO(str(ROOT / args.weights))
    rows = []
    for p in imgs:
        r = model(str(p), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        preds = [tuple(b) for b in r.boxes.xyxyn.tolist()]
        gts = load_gt(test_dir / "labels" / (p.stem + ".txt"))

        used, matched = set(), 0
        for pb in preds:
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j in used:
                    continue
                v = iou(pb, g)
                if v > best:
                    best, bj = v, j
            if best >= args.iou_hit:
                used.add(bj)
                matched += 1

        extra = len(preds) - matched
        missed = len(gts) - matched
        rows.append(dict(file=p.name, n_gt=len(gts), n_pred=len(preds),
                         matched=matched, extra=extra, missed=missed,
                         to_fix=extra + missed))

    n = len(rows)
    perfect = [r for r in rows if r["to_fix"] == 0]
    fixes = sorted(r["to_fix"] for r in rows)
    worst = fixes[int(n * 0.8):]
    tot_extra = sum(r["extra"] for r in rows)
    tot_missed = sum(r["missed"] for r in rows)
    tot_gt = sum(r["n_gt"] for r in rows)

    print(f"\n{'指标':<22}{'数值':>12}")
    print("-" * 36)
    print(f"{'一次通过率':<20}{len(perfect)/n:>12.1%}  （{len(perfect)}/{n} 张完全无误）")
    print(f"{'每图需改动框数':<18}{st.mean(fixes):>12.2f}  中位数 {st.median(fixes):.1f}")
    print(f"{'最差 20% 的图':<18}{st.mean(worst):>12.2f}  个框/张")
    print(f"{'误检合计':<22}{tot_extra:>12}")
    print(f"{'漏检合计':<22}{tot_missed:>12}")
    print(f"{'框数总量':<22}{tot_gt:>12}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    exists = out.exists()
    with open(out, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["tag", "conf", "images", "pass_rate", "mean_to_fix",
                        "median_to_fix", "worst20_to_fix", "extra", "missed", "n_gt"])
        w.writerow([args.tag, args.conf, n, round(len(perfect) / n, 4),
                    round(st.mean(fixes), 3), st.median(fixes),
                    round(st.mean(worst), 3), tot_extra, tot_missed, tot_gt])
    print(f"\n已追加 -> {out}")

    detail = ROOT / "reports/pass_rate_detail" / f"{args.tag}.csv"
    detail.parent.mkdir(parents=True, exist_ok=True)
    with open(detail, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "n_gt", "n_pred", "matched",
                                          "extra", "missed", "to_fix"])
        w.writeheader()
        w.writerows(rows)
    print(f"逐图明细 -> {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
