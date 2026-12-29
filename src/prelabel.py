#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prelabel.py —— 用 v0 模型做预标注，并核算「人工介入比例」
============================================================
这个脚本干两件事，用两个开关分别触发：

  1) --simulate   历史回放：
     把已手工标好的 3 张（31/32/33）再喂给模型，让模型也画一遍，
     然后逐框比对「模型画的」和「你画的」。
     目的不是给模型打分，而是回答一个成本问题：
         **如果当时有预标注，你需要动几个框，而不是画几个框？**
     因为这三张是你纯手工标的，所以它天然就是「无预标注」的对照组。

  2) --write      真预标注：
     把模型预测写进平台，作为「Prediction」挂到没标过的任务上。
     你进去只改错的地方，改完 Submit，就成了正式标注。

--------------------------------------------------------------------------
为什么这件事值得单独写一个脚本，而不是随手跑一把 predict：

  预标注的价值只有在**量化之后**才能写进简历/答辩。
  "模型帮我预标注，我省了很多时间"是废话；
  "115 个框里只需改动 15 个，介入比例 13%"是结论。

--------------------------------------------------------------------------
三个必须想清楚的产品决策（都在代码里体现）：

  A. 阈值往哪边偏？
     预标注场景下，**漏框比多框贵**：
       漏框 → 你要自己找位置、拖一个新框（找 + 画，慢）
       多框 → 你按一下 Delete（快）
     所以阈值应该偏低（宁多勿漏）。脚本默认 conf=0.20 而不是 0.25。

  B. 什么算「不用动」？
     IoU 是重叠面积 / 并集面积。这里有个必须诚实面对的地方：
     门槛定多严，结论就差很多，所以门槛不能拍脑袋，要有依据。

     依据是「训练时这个框够不够用」：目标检测公认 IoU≥0.5 就算正样本，
     所以 IoU≥0.55 的框拿去训练完全够。但人眼更挑，歪一点就想拖。
     因此本脚本默认用 0.70（人眼标准），并支持 --keep 放宽到 0.55
     （训练标准）——两个口径都报，让读者自己看差距。

       IoU ≥ keep         直接可用，不动
       fix ≤ IoU < keep   拖一下四条边（算 1 次介入）
       IoU < fix          删掉重画（算 1 次介入，比拖更省事）

  C. 分母用什么？
     用「人工框总数」。纯手工基线就是 100%（每个框都得画）。
     介入比例 = 需要动的框数 / 人工框总数。
     这样两个数可以直接比：100% → 13% 意味着工作量降到 1/7。

用法：
    py src/prelabel.py --simulate
    py src/prelabel.py --write --conf 0.20
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ls_client import LSClient  # noqa: E402

PROJECT_ID = 2
WEIGHTS = ROOT / "models/m0_v0/run/weights/best.pt"
IMG_DIR = ROOT / "data/timing/A/images"
REPORT = ROOT / "reports/prelabel_sim.csv"
TASK_RE = re.compile(r"([A-Za-z0-9_]{3,})\.(?:jpg|JPG|jpeg|JPEG|png)$")

# 三档判定阈值（见文件头 B 段）。默认按「人眼标准」，可用参数切到「训练标准」
IOU_KEEP = 0.70
IOU_FIX = 0.45


# ---------------------------------------------------------------------------
# 几何
# ---------------------------------------------------------------------------
def iou(a: tuple, b: tuple) -> float:
    """两个框的交并比。框格式统一为 (x1, y1, x2, y2)，0~1 归一化坐标。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def ls_box_to_xyxy(v: dict) -> tuple:
    """Label Studio 的 (x,y,width,height) 百分比 → 归一化 (x1,y1,x2,y2)。"""
    x = v["x"] / 100.0
    y = v["y"] / 100.0
    w = v["width"] / 100.0
    h = v["height"] / 100.0
    return (x, y, x + w, y + h)


def xyxy_to_ls(v: tuple, img_w: int, img_h: int) -> dict:
    """归一化 (x1,y1,x2,y2) → Label Studio result 对象。"""
    x1, y1, x2, y2 = v
    # 裁到画面内：越界框平台会拒绝
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(1.0, x2), min(1.0, y2)
    return {
        "from_name": "bbox",
        "to_name": "image",
        "type": "rectanglelabels",
        "original_width": img_w,
        "original_height": img_h,
        "image_rotation": 0,
        "value": {
            "x": round(x1 * 100, 3), "y": round(y1 * 100, 3),
            "width": round((x2 - x1) * 100, 3),
            "height": round((y2 - y1) * 100, 3),
            "rotation": 0,
            "rectanglelabels": ["formula_row"],
        },
    }


# ---------------------------------------------------------------------------
# 比对：模型画的一堆框 vs 人工画的一堆框
# ---------------------------------------------------------------------------
def match_boxes(preds: list[tuple], gts: list[tuple],
                keep_th: float = IOU_KEEP, fix_th: float = IOU_FIX) -> dict:
    """
    贪心一对一匹配。每个预测框去找 IoU 最大的、还没被占用的真值框。

    返回的四个数就是「你需要做的四类动作」：
        keep  不用动
        fix   拖一下边
        redraw 删了重画（预测框 IoU 太低，但真值框被它占了）
        add   漏标，要自己补一个
    另有一个 del_only：纯误检（附近根本没有真值框），删掉即可。
    """
    used = [False] * len(gts)
    keep = fix = redraw = del_only = 0

    # 按 IoU 从大到小决定归属，避免"先来的抢走了后面的好匹配"
    pairs = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            v = iou(p, g)
            if v > 0:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)

    matched_pred: dict[int, int] = {}
    for v, pi, gi in pairs:
        if pi in matched_pred or used[gi]:
            continue
        matched_pred[pi] = gi
        used[gi] = True
        if v >= keep_th:
            keep += 1
        elif v >= fix_th:
            fix += 1
        else:
            redraw += 1

    # 没匹配上任何真值框的预测 → 纯误检
    del_only = len(preds) - len(matched_pred)
    # 没被任何预测框覆盖的真值 → 漏标
    add = sum(1 for u in used if not u)

    touch = fix + redraw + del_only + add
    return {
        "pred": len(preds), "gt": len(gts),
        "keep": keep, "fix": fix, "redraw": redraw,
        "del_only": del_only, "add": add,
        "touch": touch,
        "ratio": (touch / len(gts)) if gts else 0.0,
    }


# ---------------------------------------------------------------------------
# 平台侧
# ---------------------------------------------------------------------------
def fetch_tasks(ls: LSClient, pid: int) -> list[dict]:
    r = ls.request("GET", f"/api/tasks/?project={pid}&page_size=200")
    return r["tasks"]


def task_meta(ls: LSClient, tid: int) -> dict:
    """
    列表接口默认不返回 annotations 明细，必须单独取一次详情。
    （这是平台 API 的取舍：列表要快，详情才给全）
    """
    return ls.request("GET", f"/api/tasks/{tid}/")


def gt_boxes(detail: dict) -> list[tuple]:
    boxes = []
    for a in detail.get("annotations") or []:
        if a.get("was_cancelled"):
            continue
        for r in a.get("result") or []:
            if r.get("type") == "rectanglelabels":
                boxes.append(ls_box_to_xyxy(r["value"]))
    return boxes


def run_model(model, img_path: Path, conf: float) -> list[tuple]:
    """推理一张图，返回归一化 (x1,y1,x2,y2) 列表（按置信度降序）。"""
    res = model.predict(str(img_path), conf=conf, imgsz=1024, verbose=False)[0]
    h, w = res.orig_shape
    out = []
    if res.boxes is None:
        return out
    for b in res.boxes:
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
        out.append((x1 / w, y1 / h, x2 / w, y2 / h))
    return out


# ---------------------------------------------------------------------------
# 两个模式
# ---------------------------------------------------------------------------
def do_simulate(ls: LSClient, model, conf: float, keep_th: float,
                project: int, img_dir: Path) -> None:
    tasks = fetch_tasks(ls, project)
    rows = []
    print(f"{'任务':<6}{'图':<16}{'人工':>5}{'模型':>5}{'不改':>5}"
          f"{'拖':>4}{'重画':>5}{'误检':>5}{'漏':>4}{'介入率':>8}")
    print("-" * 72)

    for t in tasks:
        m = TASK_RE.search(t["data"]["image"])
        if not m:
            continue
        key = m.group(1)
        detail = task_meta(ls, t["id"])
        gts = gt_boxes(detail)
        if not gts:
            continue  # 还没手工标的任务，不参与回放

        img = img_dir / f"{key}.jpg"
        if not img.exists():
            print(f"  [!] 缺图 {img}")
            continue

        preds = run_model(model, img, conf)
        st = match_boxes(preds, gts, keep_th=keep_th)
        print(f"{t['id']:<6}{key:<16}{st['gt']:>5}{st['pred']:>5}{st['keep']:>5}"
              f"{st['fix']:>4}{st['redraw']:>5}{st['del_only']:>5}{st['add']:>4}"
              f"{st['ratio']*100:>7.1f}%")
        rows.append({"task": t["id"], "image": key, "conf": conf, **st})

    if not rows:
        print("没有找到可回放的任务（需要先有手工标注）")
        return

    tot_gt = sum(r["gt"] for r in rows)
    tot_touch = sum(r["touch"] for r in rows)
    tot_keep = sum(r["keep"] for r in rows)
    tot_fix = sum(r["fix"] for r in rows)
    tot_redraw = sum(r["redraw"] for r in rows)
    tot_del = sum(r["del_only"] for r in rows)
    tot_add = sum(r["add"] for r in rows)

    # 加权工作量：把四种动作折算成「相当于画几个框」。
    # 系数是估计值 —— 画一个新框要判断位置+拖四边，拖一个已有框只调边，
    # 删一个框基本不花时间。要给评委看的话，这组系数应当明说是假设。
    W_FIX, W_DRAW, W_DEL = 1.5, 4.0, 0.5
    cost = tot_fix * W_FIX + (tot_redraw + tot_add) * W_DRAW + tot_del * W_DEL
    base = tot_gt * W_DRAW  # 纯手工基线：每个框都从零画

    print("-" * 72)
    print(f"合计 {tot_gt} 个框，模型画出 {sum(r['pred'] for r in rows)} 个")
    print(f"  不用动   {tot_keep:>4}  ({tot_keep/tot_gt*100:.1f}%)  ← 连碰都不用碰")
    print(f"  要拖一下 {tot_fix:>4}  ({tot_fix/tot_gt*100:.1f}%)")
    print(f"  要删重画 {tot_redraw:>4}")
    print(f"  纯误检   {tot_del:>4}  ← 附近没有目标，按 Delete 即可")
    print(f"  漏标     {tot_add:>4}  ← 模型没找到，要自己补")
    print(f"  框级介入比例 {tot_touch/tot_gt*100:.1f}%（纯手工基线 100%）")
    print(f"  加权工作量   {cost/base*100:.1f}%（画框=4、拖=1.5、删=0.5，假设值）")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", newline="", encoding="utf-8-sig") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)
    print(f"明细已写入 {REPORT.relative_to(ROOT)}")


def do_write(ls: LSClient, model, conf: float,
             project: int, img_dir: Path) -> None:
    from PIL import Image

    tasks = fetch_tasks(ls, project)
    written = 0
    for t in tasks:
        m = TASK_RE.search(t["data"]["image"])
        if not m:
            continue
        key = m.group(1)
        detail = task_meta(ls, t["id"])
        if gt_boxes(detail):
            print(f"  - 任务 {t['id']} ({key}) 已有标注，跳过")
            continue

        img = img_dir / f"{key}.jpg"
        preds = run_model(model, img, conf)
        if not preds:
            print(f"  - 任务 {t['id']} ({key}) 模型没画出框，跳过")
            continue

        with Image.open(img) as im:
            iw, ih = im.size
        results = [xyxy_to_ls(p, iw, ih) for p in preds]

        # 注意：预测不是挂在任务下的子资源，而是平级的 /api/predictions/，
        # task 用字段指回去。写成 /api/tasks/{id}/predictions/ 会 404。
        ls.request("POST", "/api/predictions/", {
            "task": t["id"],
            "model_version": f"m0_v0@conf{conf}",
            "score": None,
            "result": results,
        })
        written += 1
        print(f"  + 任务 {t['id']} ({key}) 写入 {len(results)} 个预测框")

    print(f"\n完成：{written} 个任务已生成预标注草稿")
    if written:
        print(f"打开 http://localhost:8080/projects/{project}/ 查看")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true", help="历史回放，算介入比例")
    ap.add_argument("--write", action="store_true", help="给未标任务写预标注")
    ap.add_argument("--conf", type=float, default=0.20,
                    help="置信度阈值，预标注建议偏低（宁多勿漏）")
    ap.add_argument("--keep", type=float, default=IOU_KEEP,
                    help="IoU 高于此值算「不用动」。0.70=人眼标准，0.55=训练标准")
    ap.add_argument("--project", type=int, default=PROJECT_ID)
    ap.add_argument("--weights", default=str(WEIGHTS),
                    help="用哪个模型生成预标注；默认 m0_v0，R3 起用线上模型")
    ap.add_argument("--img-dir", default="data/timing/A/images",
                    help="图所在目录（相对项目根）")
    args = ap.parse_args()

    if not (args.simulate or args.write):
        ap.print_help()
        return 1
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    if not weights.exists():
        print(f"[ERROR] 权重不存在：{weights}")
        return 1

    from ultralytics import YOLO
    model = YOLO(str(weights))
    ls = LSClient.from_env()
    img_dir = ROOT / args.img_dir

    if args.simulate:
        do_simulate(ls, model, args.conf, args.keep, args.project, img_dir)
    if args.write:
        do_write(ls, model, args.conf, args.project, img_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
