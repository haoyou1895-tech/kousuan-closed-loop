#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reflow.py —— 回流判定与入队
============================
这个模块回答一个问题：**用户点了「有误」，这张图值不值得拉回去重标？**

为什么不能全收
--------------
如果每一条反馈都回流，队列会立刻被两类噪声灌满：
  1. 位置微调（用户觉得框歪了 3 像素）—— 重标 1 张 + 重训 1 次的成本，
     换不回任何新信息，因为模型早就「知道」这行有题，只是边界习惯不同。
  2. 同一类错误反复上报（比如某页页脚特别爱被框）—— 收 20 张和收 200 张
     对模型的效果几乎一样，但标注成本是 10 倍。

所以判据是三层漏斗，全过才入队：

    第 1 层  框数必须有变化（漏检或误检）
             纯位置偏移 → skip_drift
    第 2 层  按错误类型限额（EDGE / BODY / MISS 各 MAX_PER_CLASS 张）
             满了 → skip_quota（排队但不落盘，等下一轮开闸）
    第 3 层  按 sha256 去重
             已收过 → skip_dup

这套判据的副作用是：前端不需要「拖框微调」功能。少一个交互，少一类噪声，
而且用户不会做白工——功能设计和判据一致，这是产品取舍，不是偷懒。

用法：
    from reflow import judge, enqueue
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFLOW = ROOT / "data" / "reflow"
PENDING = REFLOW / "pending"
MANIFEST = REFLOW / "manifest.csv"

EDGE = 0.12          # 框中心落在外圈 12% 内 → 判为「边缘」
IOU_SAME = 0.70      # 重叠超过它 → 认为是同一个框
IOU_DRIFT = 0.50     # 在 0.50~0.70 之间 → 同一个框但位置有漂移
MAX_PER_CLASS = 20   # 每类错误的名额上限

KIND_MISS = "漏检"
KIND_EDGE = "误检-边缘"
KIND_BODY = "误检-正文"

MANIFEST_FIELDS = [
    "request_id", "file", "sha256", "kinds", "n_missed", "n_extra",
    "n_drift", "n_model", "n_user", "model_tag", "conf", "enqueued_at",
    "status",
]


def iou(a: tuple, b: tuple) -> float:
    """两个框的交并比。框格式 (x1, y1, x2, y2)，坐标已归一化到 0~1。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = ((a[2] - a[0]) * (a[3] - a[1])
          + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def match(pred: list[tuple], user: list[tuple]) -> dict:
    """把模型框和用户框配对，分出「配上的 / 模型多画的 / 用户补画的」。

    用贪心配对：每个模型框找与它重叠最大的、且还没被占用的用户框。
    数量都在百级，贪心足够，不必上匈牙利算法。
    """
    pairs, used = [], set()
    for i, p in enumerate(pred):
        best, bj = 0.0, -1
        for j, u in enumerate(user):
            if j in used:
                continue
            v = iou(p, u)
            if v > best:
                best, bj = v, j
        if best >= IOU_DRIFT:
            used.add(bj)
            pairs.append((i, bj, best))
    matched_pred = {i for i, _, _ in pairs}
    extra = [i for i in range(len(pred)) if i not in matched_pred]
    missed = [j for j in range(len(user)) if j not in used]
    drift = [(i, j) for i, j, v in pairs if v < IOU_SAME]
    return {"pairs": pairs, "extra": extra, "missed": missed, "drift": drift}


def is_edge(box: tuple) -> bool:
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    return (cx > 1 - EDGE or cx < EDGE or cy > 1 - EDGE or cy < EDGE)


def judge(pred: list[tuple], user: list[tuple]) -> dict:
    """三层漏斗的第 1、2 层判定。返回结论 + 人话解释。

    pred / user 都是归一化框 (x1, y1, x2, y2)。
    """
    m = match(pred, user)
    n_extra, n_missed, n_drift = len(m["extra"]), len(m["missed"]), len(m["drift"])

    kinds = []
    if n_missed:
        kinds.append(KIND_MISS)
    body_extra = sum(1 for i in m["extra"] if not is_edge(pred[i]))
    edge_extra = n_extra - body_extra
    if edge_extra:
        kinds.append(KIND_EDGE)
    if body_extra:
        kinds.append(KIND_BODY)

    base = {
        "n_extra": n_extra, "n_missed": n_missed, "n_drift": n_drift,
        "kinds": kinds, "n_model": len(pred), "n_user": len(user),
    }

    # 第 1 层：框数没变 → 只是位置习惯不同，不值得重标
    if n_extra == 0 and n_missed == 0:
        if n_drift:
            return {**base, "action": "skip_drift",
                    "reason": f"框数一致，只有 {n_drift} 个框位置偏移。"
                              f"位置习惯差异不入队——重标换不回新信息。"}
        return {**base, "action": "skip_no_change",
                "reason": "修正结果与模型输出完全一致，无需回流。"}

    # 走到这里说明框数变了，值得进队列（第 2、3 层在 enqueue 里做）
    return {**base, "action": "reflow",
            "reason": f"框数由 {len(pred)} 变为 {len(user)}："
                      f"漏 {n_missed}、多 {n_extra}。属于结构性错误，入队。"}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_manifest() -> list[dict]:
    if not MANIFEST.exists():
        return []
    with open(MANIFEST, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def class_counts() -> dict:
    """当前队列里每类错误各收了多少张，用于限额判定。"""
    rows = _read_manifest()
    cnt = {KIND_MISS: 0, KIND_EDGE: 0, KIND_BODY: 0}
    for r in rows:
        for k in (r.get("kinds") or "").split("|"):
            if k in cnt:
                cnt[k] += 1
    return cnt


def enqueue(verdict: dict, img_path: Path, user_boxes: list[tuple],
            request_id: str, model_tag: str, conf: float) -> dict:
    """第 2、3 层：限额 + 去重，然后落盘到待标注队列。"""
    if verdict["action"] != "reflow":
        return verdict

    digest = _sha256(img_path)

    # 第 3 层：去重
    for r in _read_manifest():
        if r["sha256"] == digest:
            return {**verdict, "action": "skip_dup",
                    "reason": f"这张图（{digest[:8]}）已经回流过，不重复入队。"}

    # 第 2 层：限额。任一命中类型已满，就只记录不落盘
    cnt = class_counts()
    full = [k for k in verdict["kinds"] if cnt.get(k, 0) >= MAX_PER_CLASS]
    if full:
        return {**verdict, "action": "skip_quota",
                "reason": f"「{'、'.join(full)}」名额已满（上限 {MAX_PER_CLASS}）。"
                          f"这张记为待补，下一轮开闸再收。"}

    PENDING.mkdir(parents=True, exist_ok=True)
    img_dst = PENDING / f"{request_id}.jpg"
    if img_path.resolve() != img_dst.resolve():
        img_dst.write_bytes(img_path.read_bytes())

    # 同时存一份「用户确认后的标签」，格式和训练集一致（YOLO 归一化 cx cy w h）
    label_lines = []
    for x1, y1, x2, y2 in user_boxes:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1
        label_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    (PENDING / f"{request_id}.txt").write_text("\n".join(label_lines) + "\n",
                                              encoding="utf-8")
    (PENDING / f"{request_id}.json").write_text(
        json.dumps({"request_id": request_id, "verdict": verdict,
                    "model_tag": model_tag, "conf": conf},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    new_file = not MANIFEST.exists()
    with open(MANIFEST, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({
            "request_id": request_id, "file": img_dst.name, "sha256": digest,
            "kinds": "|".join(verdict["kinds"]), "n_missed": verdict["n_missed"],
            "n_extra": verdict["n_extra"], "n_drift": verdict["n_drift"],
            "n_model": verdict["n_model"], "n_user": verdict["n_user"],
            "model_tag": model_tag, "conf": conf,
            "enqueued_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "pending",
        })

    return {**verdict, "action": "reflow_enqueued",
            "reason": verdict["reason"] + " 已进入待标注队列。"}
