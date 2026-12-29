"""
端到端文本识别评估：YOLO 检测框 + CRNN 识别，分离"检测误差"与"识别误差"。

为什么要做这一步
    考核要求给出"文本准确率"。但文本准确率有两种口径，混在一起就没有意义：
        · 用人工标注的框去裁图识别   → 衡量的是"识别器本身有多准"（识别上限）
        · 用模型预测的框去裁图识别   → 衡量的是"用户实际拿到的结果有多准"（端到端）
    两者之差就是检测环节造成的损失。本脚本同时给出这两个口径。

模型来源
    识别器用实验 3 训练好的 CRNN（CNN+BiLSTM+CTC），权重取增强版 best.pt。
    该模型的训练集是同一批口算数据的 465 张，与本项目的 58 张锁定测试集互斥，
    因此在本测试集上评估不存在泄漏——两边的 test 划分是同一组图，模型没见过。

    CRNN 类与字符集定义复制自实验 3 的 scripts/train_crnn.py，保持结构一致，
    否则 state_dict 加载不上。复制而非 import，是为了本脚本能脱离那个目录单独运行。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "test_locked"
EXP3 = ROOT.parents[0] / "实验3"          # 大作业 → 人工智能课程实训 → 实验3
LABEL_JSON = EXP3 / "实验3" / "origin" / "Label.json"

IMG_H, MAX_W, BLANK = 32, 512, 0


class CRNN(nn.Module):
    """CNN(BatchNorm) + 2 层 BiLSTM + CTC，宽度下采样 4 倍。与实验 3 完全一致。"""

    def __init__(self, nclass: int, hidden: int = 256):
        super().__init__()

        def blk(cin, cout, pool):
            layers = [nn.Conv2d(cin, cout, 3, 1, 1, bias=False),
                      nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(pool))
            return layers

        self.cnn = nn.Sequential(
            *blk(1, 64, (2, 2)),
            *blk(64, 128, (2, 2)),
            *blk(128, 256, (2, 1)),
            *blk(256, 256, (2, 1)),
            *blk(256, 512, (2, 1)),
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden * 2, nclass)

    def forward(self, x):
        f = self.cnn(x)
        f = f.squeeze(2).permute(0, 2, 1)
        f, _ = self.rnn(f)
        return self.fc(f)


class Charset:
    def __init__(self, chars: list[str]):
        self.chars = chars
        self.itos = {i + 1: c for i, c in enumerate(chars)}
        self.n = len(chars) + 1

    def decode(self, ids) -> str:
        out, prev = [], -1
        for i in ids:
            i = int(i)
            if i != prev and i != BLANK:
                out.append(self.itos.get(i, ""))
            prev = i
        return "".join(out)


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def read_gt(path: Path) -> dict[str, list[tuple]]:
    """从 Label Studio 导出里取每张图的框与人工转录文本。坐标为百分比，转成 0~1。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[tuple]] = {}
    for rec in data:
        name = rec["data"]["image"].split("/")[-1]
        anns = [a for a in (rec.get("annotations") or []) if not a.get("was_cancelled")]
        if not anns:
            continue
        boxes = []
        for r in anns[-1]["result"]:
            v = r.get("value") or {}
            if "x" not in v:          # 跳过 relation / 非矩形结果
                continue
            txt = (r.get("meta") or {}).get("text", [""])
            txt = txt[0] if isinstance(txt, list) else str(txt)
            x, y = v["x"] / 100, v["y"] / 100
            w, h = v["width"] / 100, v["height"] / 100
            boxes.append((x, y, x + w, y + h, txt))
        out[name] = boxes
    return out


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@torch.no_grad()
def rec_line(model, cs: Charset, img: np.ndarray, box, pad: float = 0.02) -> str:
    """裁出框内区域并识别。pad 是外扩比例，防止字被切掉边角。"""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    xa = max(0, int((x1 - dx) * W))
    xb = min(W, int((x2 + dx) * W))
    ya = max(0, int((y1 - dy) * H))
    yb = min(H, int((y2 + dy) * H))
    if xb - xa < 4 or yb - ya < 4:
        return ""
    crop = img[ya:yb, xa:xb]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    nw = max(8, int(round(gray.shape[1] * IMG_H / max(gray.shape[0], 1))))
    nw = min(nw, MAX_W)
    g = cv2.resize(gray, (nw, IMG_H), interpolation=cv2.INTER_LINEAR)
    x = g.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    logits = model(torch.from_numpy(x)[None, None])
    return cs.decode(logits.argmax(2)[0].tolist())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crnn", default=str(EXP3 / "exp3_ocr_yolo"
                                         / "outputs" / "crnn" / "aug" / "best.pt"))
    ap.add_argument("--weights", default="models/m2_v2_s43/run/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--tag", default="m2_v2_s43")
    args = ap.parse_args()

    from ultralytics import YOLO

    ckpt = torch.load(args.crnn, map_location="cpu", weights_only=False)
    cs = Charset(ckpt["charset"])
    model = CRNN(cs.n).eval()
    model.load_state_dict(ckpt["model"])
    print(f"识别器载入：{Path(args.crnn).name}  字符集 {len(cs.chars)} 类  epoch={ckpt.get('epoch')}")

    gt = read_gt(LABEL_JSON)
    det = YOLO(str(ROOT / args.weights))

    files = sorted((TEST / "images").iterdir())
    n_line = n_det_miss = 0
    ok_gt = ok_e2e = 0
    ed_gt = ed_e2e = len_gt = 0
    rows = []
    for f in files:
        g = gt.get(f.name)
        if not g:
            print("跳过（无 GT）：", f.name)
            continue
        img = cv2.imread(str(f))
        H, W = img.shape[:2]
        res = det(str(f), conf=args.conf, imgsz=args.imgsz, device="cpu", verbose=False)[0]
        preds = res.boxes.xyxy.tolist()
        preds = [(x1 / W, y1 / H, x2 / W, y2 / H) for x1, y1, x2, y2 in preds]

        for box in g:
            x1, y1, x2, y2, text = box
            n_line += 1
            len_gt += len(text)

            # 口径一：用人工框裁图 → 识别器上限
            p1 = rec_line(model, cs, img, (x1, y1, x2, y2))
            e1 = edit_distance(p1, text)
            ed_gt += e1
            if p1 == text:
                ok_gt += 1

            # 口径二：用与它 IoU 最大的预测框裁图 → 用户实际拿到的结果
            best_iou, best_box = 0.0, None
            for pb in preds:
                v = iou((x1, y1, x2, y2), pb)
                if v > best_iou:
                    best_iou, best_box = v, pb
            if best_iou >= 0.5 and best_box is not None:
                p2 = rec_line(model, cs, img, best_box)
            else:
                p2 = ""          # 检测没找到这一行，下游自然也没有文本
                n_det_miss += 1
            e2 = edit_distance(p2, text)
            ed_e2e += e2
            if p2 == text:
                ok_e2e += 1

            rows.append(dict(image=f.name, gt=text, pred_gt_box=p1,
                             pred_e2e=p2, iou=round(best_iou, 3),
                             ed_gt=e1, ed_e2e=e2))

    n = max(n_line, 1)
    print(f"\n共 {len(files)} 张 / {n_line} 行")
    print(f"{'口径':<16}{'行准确率':>10}{'字符准确率':>12}{'CER':>8}")
    print(f"{'人工框（识别上限）':<16}{ok_gt/n:>10.2%}{1-ed_gt/max(len_gt,1):>12.2%}{ed_gt/max(len_gt,1):>8.2%}")
    print(f"{'预测框（端到端）':<16}{ok_e2e/n:>10.2%}{1-ed_e2e/max(len_gt,1):>12.2%}{ed_e2e/max(len_gt,1):>8.2%}")
    print(f"\n检测漏掉的行：{n_det_miss} / {n_line}（{n_det_miss/n:.2%}）")

    # 有些框人工画了但没转录文本（实验 3 的标注遗漏），这些行无论识别什么都算错，
    # 会把行准确率系统性地压低。单独剔出来再算一遍，作为报告的主口径。
    nz = [r for r in rows if r["gt"].strip()]
    empty = [r for r in rows if not r["gt"].strip()]
    if empty:
        per = {}
        for r in empty:
            per[r["image"]] = per.get(r["image"], 0) + 1
        top = sorted(per.items(), key=lambda kv: -kv[1])[:3]
        print(f"\n人工未转录（GT 为空）的行：{len(empty)} / {n_line}，"
              f"集中在 {', '.join(f'{k}×{v}' for k, v in top)}")
        m = max(len(nz), 1)
        ok1 = sum(1 for r in nz if r["gt"] == r["pred_gt_box"])
        ok2 = sum(1 for r in nz if r["gt"] == r["pred_e2e"])
        L = sum(len(r["gt"]) for r in nz)
        d1 = sum(int(r["ed_gt"]) for r in nz)
        d2 = sum(int(r["ed_e2e"]) for r in nz)
        print(f"剔除后 {m} 行：")
        print(f"{'人工框（识别上限）':<16}{ok1/m:>10.2%}{1-d1/max(L,1):>12.2%}{d1/max(L,1):>8.2%}")
        print(f"{'预测框（端到端）':<16}{ok2/m:>10.2%}{1-d2/max(L,1):>12.2%}{d2/max(L,1):>8.2%}")

    out = ROOT / "reports" / f"ocr_e2e_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "lines": n_line,
        "images": len(files),
        "gt_box": {"line_acc": ok_gt / n, "char_acc": 1 - ed_gt / max(len_gt, 1),
                   "cer": ed_gt / max(len_gt, 1)},
        "e2e": {"line_acc": ok_e2e / n, "char_acc": 1 - ed_e2e / max(len_gt, 1),
                "cer": ed_e2e / max(len_gt, 1)},
        "det_miss_lines": n_det_miss,
    }
    if empty:
        m = max(len(nz), 1)
        L = max(sum(len(r["gt"]) for r in nz), 1)
        summary["dropped_empty_gt"] = len(empty)
        summary["lines_clean"] = len(nz)
        summary["gt_box_clean"] = {
            "line_acc": sum(1 for r in nz if r["gt"] == r["pred_gt_box"]) / m,
            "char_acc": 1 - sum(int(r["ed_gt"]) for r in nz) / L,
        }
        summary["e2e_clean"] = {
            "line_acc": sum(1 for r in nz if r["gt"] == r["pred_e2e"]) / m,
            "char_acc": 1 - sum(int(r["ed_e2e"]) for r in nz) / L,
        }
    (ROOT / "reports" / f"ocr_e2e_{args.tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
