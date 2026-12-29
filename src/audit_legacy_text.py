#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_legacy_text.py —— 历史检测框与人工转录真值对账（只读诊断）
================================================================
用途
    实验3 的历史 YOLO 检测标签（data/raw/legacy_labels）只有框；同一批页面的
    人工转录文本保存在相邻 实验3/实验3/origin/Label.json。两者按「不区分大小写
    的原文件名主干」对齐后，本工具只做一致性检查：

      1. 每页：检测框数、Label.json 带坐标记录数、带文本/空文本数、坐标异常、
         重复框、数量差；
      2. 用归一化坐标计算 IoU，按 IoU 从高到低做确定性一对一贪心匹配；
      3. 保留候选冲突索引与未匹配索引，供人工核查；
      4. 输出 UTF-8 CSV 与汇总 JSON 到 reports/audit_text/。

边界（务必保持）
    · 只读输入；只写 reports/audit_text/；不生成或修改任何训练标签；
    · 不输出原始转录文本、不输出图片；CSV 中只保留 has_text / text_len；
    · 只用标准库；不联网、不读数据库、不训练。

Label.json 解析口径与 src/eval_ocr_e2e.py 的 read_gt 对齐：
    取每条 record 的「最后一个未被取消的 annotation」的 result；
    只取 value 中含 x 的结果（矩形框，跳过 relation 等）；坐标 /100 归一化；
    文本取 meta.text（list 取第一个元素）。这里额外容错缺失/非字符串 meta，
    并只记录长度与是否为空。

同名歧义
    在同一数据源内，如果多个文件/记录经 casefold 后映射到同一文件名主干
    （例如 1.jpg 与 1.JPG 同时存在），整组列进 ambiguous_names.csv 并排除出
    自动对账，不做任意取舍。

用法
    python src/audit_legacy_text.py
    python src/audit_legacy_text.py --images data/raw/images \
        --legacy-labels data/raw/legacy_labels \
        --label-json ../实验3/实验3/origin/Label.json \
        --out reports/audit_text --iou-threshold 0.5
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = ROOT / "data" / "raw" / "images"
DEFAULT_LEGACY = ROOT / "data" / "raw" / "legacy_labels"
DEFAULT_LABEL_JSON = ROOT.parent / "实验3" / "实验3" / "origin" / "Label.json"
DEFAULT_OUT = ROOT / "reports" / "audit_text"

TOL = 1e-9          # 归一化坐标越界容差（吸收浮点误差/百分比换算误差；6 位小数越界仍会报出）
DEFAULT_DUP_IOU = 0.99

PAGE_FIELDS = [
    "key", "status", "split", "image_file", "legacy_file", "label_name",
    "image_count", "legacy_count", "label_count",
    "legacy_boxes", "label_records", "label_with_text", "label_empty_text",
    "count_diff", "matched_pairs", "unmatched_legacy", "unmatched_label",
    "conflict_pairs", "legacy_abnormal", "label_abnormal",
    "legacy_dup_extra", "label_dup_extra", "flags", "note",
]
LEGACY_FIELDS = [
    "page", "split", "index", "status", "matched_label_index", "iou",
    "best_label_index", "best_iou", "candidates_ge_threshold", "conflict",
    "abnormal_coords", "abnormal_detail", "duplicate_group",
    "x1", "y1", "x2", "y2",
]
LABEL_FIELDS = [
    "page", "split", "page_status", "index", "status", "matched_legacy_index",
    "iou", "best_legacy_index", "best_iou", "candidates_ge_threshold",
    "conflict", "has_text", "text_len", "abnormal_coords", "abnormal_detail",
    "duplicate_group", "x1", "y1", "x2", "y2",
]
MATCH_FIELDS = [
    "page", "split", "legacy_index", "label_index", "iou",
    "label_has_text", "label_text_len", "legacy_candidates",
    "label_candidates", "conflict",
]
UNMATCHED_LEGACY_FIELDS = [
    "page", "split", "legacy_index", "reason", "best_label_index",
    "best_iou", "candidates_ge_threshold", "x1", "y1", "x2", "y2",
]
UNMATCHED_LABEL_FIELDS = [
    "page", "split", "label_index", "reason", "best_legacy_index",
    "best_iou", "candidates_ge_threshold", "has_text", "text_len",
    "x1", "y1", "x2", "y2",
]
CONFLICT_FIELDS = [
    "page", "split", "legacy_index", "label_index", "iou",
    "legacy_candidates", "label_candidates", "chosen", "reason",
]
ISSUE_FIELDS = ["page", "split", "source", "index", "issue_type", "detail"]
AMBIGUOUS_FIELDS = ["key", "source", "entry", "split", "detail"]


def fmt(v, nd: int = 6) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return ""
        return f"{v:.{nd}f}"
    return str(v)


def page_sort_key(key: str):
    parts = re.split(r"(\d+)", key)
    out = []
    for p in parts:
        if not p:
            continue
        out.append((0, int(p)) if p.isdigit() else (1, p))
    return tuple(out)


def key_of(filename: str) -> str:
    """不区分大小写的原文件名主干（1.JPG / 1.jpg / 1.txt → '1'）。"""
    return Path(filename).stem.casefold()


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def scan_source(root: Path, suffix: str | None = None) -> list[dict]:
    """扫描目录：有子目录则按子目录名作为 split，否则直接扫描根目录。"""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在：{root}")
    subs = [d for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    dirs = [(d.name, d) for d in subs] or [("", root)]
    entries = []
    for split, d in dirs:
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.name.startswith("."):
                continue
            if suffix is not None and p.suffix.casefold() != suffix:
                continue
            entries.append({"name": p.name, "split": split, "path": p})
    return entries


def parse_legacy_file(path: Path) -> list[dict]:
    """读取一个 YOLO 标签文件（class cx cy w h），返回逐行记录；不丢弃异常行。"""
    rows: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        return [{"index": 0, "usable": False, "abnormal": True,
                 "abnormal_detail": f"read_error:{type(exc).__name__}",
                 "x1": None, "y1": None, "x2": None, "y2": None, "raw": None}]
    idx = 0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        issues: list[str] = []
        parts = s.split()
        cx = cy = w = h = float("nan")
        x1 = y1 = x2 = y2 = None
        numeric_ok = False
        if len(parts) != 5:
            issues.append(f"field_count={len(parts)}!=5")
        else:
            try:
                cx, cy, w, h = (float(t) for t in parts[1:])
                numeric_ok = True
            except ValueError:
                issues.append("non_numeric")
            if numeric_ok and not all(math.isfinite(v) for v in (cx, cy, w, h)):
                numeric_ok = False
                issues.append("non_finite")
            if numeric_ok:
                if parts[0] not in ("0", "0.0"):
                    issues.append(f"class={parts[0]}!=0")
                if w <= 0:
                    issues.append("width<=0")
                if h <= 0:
                    issues.append("height<=0")
                if w > 0 and h > 0:
                    x1, y1 = cx - w / 2, cy - h / 2
                    x2, y2 = cx + w / 2, cy + h / 2
                    if x1 < -TOL:
                        issues.append(f"x1<0({x1:.6f})")
                    if y1 < -TOL:
                        issues.append(f"y1<0({y1:.6f})")
                    if x2 > 1 + TOL:
                        issues.append(f"x2>1({x2:.6f})")
                    if y2 > 1 + TOL:
                        issues.append(f"y2>1({y2:.6f})")
        usable = bool(numeric_ok and w > 0 and h > 0 and x1 is not None)
        rows.append({
            "index": idx, "usable": usable, "abnormal": bool(issues),
            "abnormal_detail": ";".join(issues),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "raw": (cx, cy, w, h) if numeric_ok else None,
        })
        idx += 1
    return rows


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def parse_label_json(path: Path) -> list[dict]:
    """解析 Label.json，口径与 read_gt 对齐；不保留原始文本，只留 has_text/text_len。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Label.json 顶层不是 list")
    out = []
    for rec in raw:
        img_ref = str(((rec or {}).get("data") or {}).get("image", ""))
        name = Path(img_ref).name
        key = Path(name).stem.casefold()
        all_anns = rec.get("annotations") or []
        active = [a for a in all_anns if isinstance(a, dict) and not a.get("was_cancelled")]
        coord: list[dict] = []
        skipped = 0
        if active:
            result = active[-1].get("result") or []
            for r in result:
                if not isinstance(r, dict):
                    skipped += 1
                    continue
                v = r.get("value") or {}
                if not isinstance(v, dict) or "x" not in v:
                    skipped += 1
                    continue
                issues: list[str] = []
                x = v.get("x")
                y = v.get("y")
                w = v.get("width")
                h = v.get("height")
                ok = all(_num(q) for q in (x, y, w, h))
                x1 = y1 = x2 = y2 = None
                if not ok:
                    issues.append("non_numeric_coord")
                else:
                    x, y, w, h = float(x), float(y), float(w), float(h)
                    if not all(math.isfinite(q) for q in (x, y, w, h)):
                        ok = False
                        issues.append("non_finite_coord")
                    else:
                        if w <= 0:
                            issues.append("width<=0")
                        if h <= 0:
                            issues.append("height<=0")
                        if w > 0 and h > 0:
                            x1, y1 = x / 100.0, y / 100.0
                            x2, y2 = (x + w) / 100.0, (y + h) / 100.0
                            if x1 < -TOL:
                                issues.append(f"x1<0({x1:.6f})")
                            if y1 < -TOL:
                                issues.append(f"y1<0({y1:.6f})")
                            if x2 > 1 + TOL:
                                issues.append(f"x2>1({x2:.6f})")
                            if y2 > 1 + TOL:
                                issues.append(f"y2>1({y2:.6f})")
                # 文本：只计算是否为空与长度，绝不保留内容
                meta = r.get("meta") or {}
                txt = meta.get("text", "") if isinstance(meta, dict) else ""
                if isinstance(txt, list):
                    txt = txt[0] if txt else ""
                if txt is None:
                    txt = ""
                txt_s = str(txt).strip()
                usable = bool(ok and w > 0 and h > 0 and x1 is not None)
                coord.append({
                    "index": len(coord), "usable": usable,
                    "abnormal": bool(issues), "abnormal_detail": ";".join(issues),
                    "has_text": bool(txt_s), "text_len": len(txt_s),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                })
        out.append({
            "key": key, "name": name,
            "n_annotations_raw": len(all_anns),
            "n_annotations_active": len(active),
            "no_active_annotation": not active,
            "skipped_non_coord": skipped,
            "records": coord,
        })
    return out


def find_duplicates(items: list[dict], dup_iou: float):
    """同一页同一来源内的重复框：成对 IoU >= dup_iou，连通分量成组。"""
    n = len(items)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    max_edge: dict[int, float] = {}
    for a in range(n):
        if not items[a]["usable"]:
            continue
        ba = (items[a]["x1"], items[a]["y1"], items[a]["x2"], items[a]["y2"])
        for b in range(a + 1, n):
            if not items[b]["usable"]:
                continue
            v = iou(ba, (items[b]["x1"], items[b]["y1"], items[b]["x2"], items[b]["y2"]))
            if v >= dup_iou:
                union(a, b)
                root = find(a)
                max_edge[root] = max(max_edge.get(root, 0.0), v)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        if not items[i]["usable"]:
            continue
        groups[find(i)].append(i)
    dup_group_of: dict[int, str] = {}
    group_info = []
    for root, members in groups.items():
        if len(members) < 2:
            continue
        idxs = [items[m]["index"] for m in members]
        label = "|".join(str(x) for x in idxs)
        for m in members:
            dup_group_of[items[m]["index"]] = label
        group_info.append({
            "indices": idxs, "size": len(idxs),
            "max_iou": round(max_edge.get(root, 0.0), 6),
        })
    group_info.sort(key=lambda g: g["indices"][0])
    return dup_group_of, group_info


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def rate_obj(name: str, num: int, den: int, definition: str) -> dict:
    return {
        "name": name, "numerator": int(num), "denominator": int(den),
        "value": round(num / den, 6) if den else None,
        "definition": definition,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="历史检测框与 Label.json 人工转录只读对账")
    ap.add_argument("--images", default=str(DEFAULT_IMAGES), help="原图根目录（含 train/val/test 子目录或直接放图）")
    ap.add_argument("--legacy-labels", default=str(DEFAULT_LEGACY), help="历史 YOLO 标签根目录")
    ap.add_argument("--label-json", default=str(DEFAULT_LABEL_JSON), help="实验3 origin/Label.json 路径")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录（默认 reports/audit_text）")
    ap.add_argument("--iou-threshold", type=float, default=0.5, help="一对一匹配 IoU 阈值，默认 0.5")
    ap.add_argument("--dup-iou", type=float, default=DEFAULT_DUP_IOU, help="同页同源重复框判定 IoU 阈值，默认 0.99")
    args = ap.parse_args()

    if not (0.0 < args.iou_threshold <= 1.0):
        ap.error("--iou-threshold 必须在 (0, 1] 内")
    if not (0.0 < args.dup_iou <= 1.0):
        ap.error("--dup-iou 必须在 (0, 1] 内")

    images_root = Path(args.images)
    legacy_root = Path(args.legacy_labels)
    label_json_path = Path(args.label_json)
    out_dir = Path(args.out)
    thr = args.iou_threshold
    dup_iou = args.dup_iou

    try:
        image_entries = scan_source(images_root)
        legacy_entries = scan_source(legacy_root, suffix=".txt")
        if not label_json_path.exists():
            raise FileNotFoundError(f"找不到 Label.json：{label_json_path}")
        label_records = parse_label_json(label_json_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    # ---------- 按不区分大小写的文件名主干分组 ----------
    def group_entries(entries, with_path=False):
        g = defaultdict(list)
        for e in entries:
            e = dict(e)
            e["key"] = key_of(e["name"])
            g[e["key"]].append(e)
        return g

    img_g = group_entries(image_entries)
    leg_g = group_entries(legacy_entries)
    lab_g = defaultdict(list)
    for rec in label_records:
        lab_g[rec["key"]].append(rec)

    all_keys = sorted(set(img_g) | set(leg_g) | set(lab_g), key=page_sort_key)

    # ---------- 输出容器 ----------
    page_rows: list[dict] = []
    legacy_rows_out: list[dict] = []
    label_rows_out: list[dict] = []
    matched_rows: list[dict] = []
    unmatched_legacy_rows: list[dict] = []
    unmatched_label_rows: list[dict] = []
    conflict_rows: list[dict] = []
    issue_rows: list[dict] = []
    ambiguous_rows: list[dict] = []

    page_meta: dict[str, dict] = {}
    duplicate_groups_all: list[dict] = []
    split_totals = defaultdict(Counter)

    def add_issue(page, split, source, index, issue_type, detail):
        issue_rows.append({
            "page": page, "split": split, "source": source,
            "index": "" if index is None else str(index),
            "issue_type": issue_type, "detail": detail,
        })

    for key in all_keys:
        imgs = img_g.get(key, [])
        legs = leg_g.get(key, [])
        labs = lab_g.get(key, [])
        counts = {"image_count": len(imgs), "legacy_count": len(legs), "label_count": len(labs)}
        amb = []
        if len(imgs) > 1:
            amb.append("images")
        if len(legs) > 1:
            amb.append("legacy_labels")
        if len(labs) > 1:
            amb.append("label_json")
        display = (imgs[0]["name"] if imgs else (labs[0]["name"] if labs else (legs[0]["name"] if legs else key)))

        # ---------- 同名歧义：整组单列，不自动对账 ----------
        if amb:
            for src_name, entries, name_field in (
                ("images", imgs, "name"), ("legacy_labels", legs, "name"), ("label_json", labs, "name"),
            ):
                for e in entries:
                    ambiguous_rows.append({
                        "key": key, "source": src_name,
                        "entry": e.get(name_field, ""),
                        "split": e.get("split", ""),
                        "detail": f"case-insensitive collision in {','.join(amb)}; excluded from auto reconciliation",
                    })
            add_issue(display, "", "page", None, "ambiguous_name",
                      f"collision in {','.join(amb)}; counts img={len(imgs)} leg={len(legs)} lab={len(labs)}; excluded")
            row = {k: "" for k in PAGE_FIELDS}
            row.update({"key": key, "status": "ambiguous_name", "image_file": imgs[0]["name"] if imgs else "",
                        "legacy_file": legs[0]["name"] if legs else "", "label_name": labs[0]["name"] if labs else "",
                        **counts, "flags": "ambiguous_name"})
            page_rows.append(row)
            continue

        status = "ok"
        if imgs and legs and labs:
            status = "ok"
        elif labs and not imgs and not legs:
            status = "label_only"
        elif imgs and legs and not labs:
            status = "missing_label"
        elif imgs and not legs and labs:
            status = "missing_legacy"
        elif legs and not imgs and labs:
            status = "missing_image"
        elif imgs and not legs and not labs:
            status = "missing_label_and_legacy"
        elif legs and not imgs and not labs:
            status = "missing_image_and_label"

        split = imgs[0]["split"] if imgs else (legs[0]["split"] if legs and status == "missing_label" else "")
        image_name = imgs[0]["name"] if imgs else ""
        legacy_name = legs[0]["name"] if legs else ""
        label_name = labs[0]["name"] if labs else ""
        label_rec = labs[0] if labs else None

        flags: list[str] = []
        note_parts: list[str] = []

        # ---------- 非 ok 页 ----------
        if status != "ok":
            if status == "label_only":
                flags.append("label_only")
                add_issue(label_name, split, "label_json", None, "label_only_page",
                          "exists in Label.json but not in images/legacy_labels")
                if label_rec["no_active_annotation"]:
                    flags.append("no_active_annotation")
                    add_issue(label_name, split, "label_json", None, "no_active_annotation",
                              "no non-cancelled annotation; 0 coordinate records")
                    note_parts.append("no active annotation")
                elif not label_rec["records"]:
                    note_parts.append("last active annotation has 0 coordinate records")
                if label_rec["records"]:
                    flags.append("extra_page_with_boxes")
                    add_issue(label_name, split, "label_json", None, "extra_label_page_with_boxes",
                              f"{len(label_rec['records'])} coordinate records on page absent from raw images")
                # 把额外页的坐标记录也写入 label_records.csv，标注 page_status=label_only
                for r in label_rec["records"]:
                    label_rows_out.append({
                        "page": key, "split": "", "page_status": "label_only",
                        "index": r["index"], "status": "label_only_page",
                        "matched_legacy_index": "", "iou": "",
                        "best_legacy_index": "", "best_iou": "",
                        "candidates_ge_threshold": 0, "conflict": "no",
                        "has_text": fmt(r["has_text"]), "text_len": r["text_len"],
                        "abnormal_coords": fmt(r["abnormal"]),
                        "abnormal_detail": r["abnormal_detail"],
                        "duplicate_group": "",
                        "x1": fmt(r["x1"]), "y1": fmt(r["y1"]),
                        "x2": fmt(r["x2"]), "y2": fmt(r["y2"]),
                    })
                    if r["abnormal"]:
                        add_issue(key, "", "label_json", r["index"], "abnormal_coords", r["abnormal_detail"])
                    if not r["has_text"]:
                        add_issue(key, "", "label_json", r["index"], "empty_text", "text_len=0")
                nrec = len(label_rec["records"])
                nwith = sum(1 for r in label_rec["records"] if r["has_text"])
                row = {k: "" for k in PAGE_FIELDS}
                row.update({
                    "key": key, "status": status, "split": "", "image_file": "",
                    "legacy_file": "", "label_name": label_name, **counts,
                    "legacy_boxes": 0, "label_records": nrec,
                    "label_with_text": nwith, "label_empty_text": nrec - nwith,
                    "count_diff": "", "matched_pairs": "", "unmatched_legacy": "",
                    "unmatched_label": "", "conflict_pairs": 0,
                    "legacy_abnormal": 0, "label_abnormal": sum(1 for r in label_rec["records"] if r["abnormal"]),
                    "legacy_dup_extra": 0, "label_dup_extra": 0,
                    "flags": ";".join(flags), "note": "; ".join(note_parts),
                })
                page_rows.append(row)
                page_meta[key] = {"status": status, "split": "", "display": label_name, "flags": flags}
                continue
            else:
                # 缺少某一侧数据
                for flag in status.split("_"):
                    if flag in ("missing", "label", "legacy", "image"):
                        continue
                flags.append(status)
                if not imgs:
                    add_issue(key, split, "page", None, "missing_image", "no image file for this key")
                if not legs:
                    add_issue(key, split, "legacy_labels", None, "missing_legacy_label", "no legacy label file")
                if not labs:
                    add_issue(key, split, "label_json", None, "missing_label_record", "no Label.json record")
                row = {k: "" for k in PAGE_FIELDS}
                row.update({"key": key, "status": status, "split": split, "image_file": image_name,
                            "legacy_file": legacy_name, "label_name": label_name, **counts,
                            "flags": ";".join(flags), "note": "incomplete source coverage"})
                page_rows.append(row)
                page_meta[key] = {"status": status, "split": split, "display": display, "flags": flags}
                continue

        # ---------- ok 页：读取两侧明细 ----------
        leg_rows = parse_legacy_file(legs[0]["path"])
        lab_rows = label_rec["records"]
        if imgs[0]["split"] != legs[0]["split"]:
            flags.append("split_mismatch")
            add_issue(key, split, "page", None, "split_mismatch",
                      f"image_split={imgs[0]['split']} legacy_split={legs[0]['split']}")
        if label_rec["no_active_annotation"]:
            flags.append("no_active_annotation")
            add_issue(key, split, "label_json", None, "no_active_annotation", "no non-cancelled annotation")
        if label_rec["skipped_non_coord"]:
            note_parts.append(f"skipped_non_coord={label_rec['skipped_non_coord']}")

        # 重复框检测（同页同源）
        leg_dup_map, leg_dups = find_duplicates(leg_rows, dup_iou)
        lab_dup_map, lab_dups = find_duplicates(lab_rows, dup_iou)
        for src, groups in (("legacy_labels", leg_dups), ("label_json", lab_dups)):
            for g in groups:
                duplicate_groups_all.append({
                    "page": key, "split": split, "source": src,
                    "indices": g["indices"], "size": g["size"], "max_iou": g["max_iou"],
                })
                add_issue(key, split, src, g["indices"][0], "duplicate_box",
                          "duplicate_group=" + "|".join(str(x) for x in g["indices"])
                          + f"; size={g['size']}; max_iou={g['max_iou']:.6f}")
        leg_dup_extra = sum(g["size"] - 1 for g in leg_dups)
        lab_dup_extra = sum(g["size"] - 1 for g in lab_dups)

        # 坐标异常 & 空文本 issues
        for r in leg_rows:
            if r["abnormal"]:
                add_issue(key, split, "legacy_labels", r["index"], "abnormal_coords", r["abnormal_detail"])
        for r in lab_rows:
            if r["abnormal"]:
                add_issue(key, split, "label_json", r["index"], "abnormal_coords", r["abnormal_detail"])
            if not r["has_text"]:
                add_issue(key, split, "label_json", r["index"], "empty_text", "text_len=0")

        # ---------- IoU 候选与确定性一对一贪心匹配 ----------
        candidates = []
        for rl in leg_rows:
            if not rl["usable"]:
                continue
            bl = (rl["x1"], rl["y1"], rl["x2"], rl["y2"])
            for rb in lab_rows:
                if not rb["usable"]:
                    continue
                v = iou(bl, (rb["x1"], rb["y1"], rb["x2"], rb["y2"]))
                if v >= thr:
                    candidates.append((v, rl["index"], rb["index"]))
        candidates.sort(key=lambda t: (-t[0], t[1], t[2]))

        cand_leg = Counter(i for _, i, _ in candidates)
        cand_lab = Counter(j for _, _, j in candidates)
        matched_leg: dict[int, tuple[int, float]] = {}
        matched_lab: dict[int, tuple[int, float]] = {}
        for v, i, j in candidates:
            if i in matched_leg or j in matched_lab:
                continue
            matched_leg[i] = (j, v)
            matched_lab[j] = (i, v)

        # 候选关系写 conflicts.csv（存在任一侧多候选的候选对）
        conflict_pair_count = 0
        for v, i, j in candidates:
            cl, cb = cand_leg[i], cand_lab[j]
            if cl > 1 or cb > 1:
                conflict_pair_count += 1
                reasons = []
                if cl > 1:
                    reasons.append("legacy_multi_candidate")
                if cb > 1:
                    reasons.append("label_multi_candidate")
                conflict_rows.append({
                    "page": key, "split": split, "legacy_index": i, "label_index": j,
                    "iou": fmt(v), "legacy_candidates": cl, "label_candidates": cb,
                    "chosen": "yes" if matched_leg.get(i, (None,))[0] == j else "no",
                    "reason": ";".join(reasons),
                })
        conflict_leg = sum(1 for c in cand_leg.values() if c > 1)
        conflict_lab = sum(1 for c in cand_lab.values() if c > 1)

        # 每个 legacy 框的 best 候选（用于 unmatched 提示与 legacy_boxes.csv）
        def best_against(box, others):
            best_idx, best_val = None, 0.0
            b = (box["x1"], box["y1"], box["x2"], box["y2"])
            for o in others:
                if not o["usable"]:
                    continue
                v = iou(b, (o["x1"], o["y1"], o["x2"], o["y2"]))
                if best_idx is None or v > best_val or (v == best_val and o["index"] < best_idx):
                    best_idx, best_val = o["index"], v
            return best_idx, best_val

        # 写 legacy_boxes.csv（并收集每页 unmatched）
        page_unmatched_leg = []
        for r in leg_rows:
            mi = matched_leg.get(r["index"])
            if mi is not None:
                m_idx, m_iou = mi
                status_s = "matched"
                best_idx, best_val = m_idx, m_iou
                legacy_rows_out.append({
                    "page": key, "split": split, "index": r["index"], "status": status_s,
                    "matched_label_index": m_idx, "iou": fmt(m_iou),
                    "best_label_index": best_idx, "best_iou": fmt(best_val),
                    "candidates_ge_threshold": cand_leg.get(r["index"], 0),
                    "conflict": fmt(cand_leg.get(r["index"], 0) > 1),
                    "abnormal_coords": fmt(r["abnormal"]), "abnormal_detail": r["abnormal_detail"],
                    "duplicate_group": leg_dup_map.get(r["index"], ""),
                    "x1": fmt(r["x1"]), "y1": fmt(r["y1"]), "x2": fmt(r["x2"]), "y2": fmt(r["y2"]),
                })
            else:
                cand_n = cand_leg.get(r["index"], 0)
                if not r["usable"]:
                    best_idx, best_val = None, None
                else:
                    if r["x1"] is not None:
                        best_idx, best_val = best_against(r, lab_rows)
                    else:
                        best_idx, best_val = None, None
                if not r["usable"]:
                    reason = "invalid_coords"
                elif not lab_rows:
                    reason = "no_label_records"
                elif cand_n > 0:
                    reason = "candidate_taken_by_higher_iou"
                else:
                    reason = "below_threshold"
                urow = {
                    "page": key, "split": split, "legacy_index": r["index"], "reason": reason,
                    "best_label_index": best_idx if best_idx is not None else "",
                    "best_iou": fmt(best_val), "candidates_ge_threshold": cand_n,
                    "x1": fmt(r["x1"]), "y1": fmt(r["y1"]), "x2": fmt(r["x2"]), "y2": fmt(r["y2"]),
                }
                unmatched_legacy_rows.append(urow)
                page_unmatched_leg.append(urow)
                detail = (f"best_iou={best_val:.6f}" if best_val is not None else "no usable counterpart") \
                    + f"; candidates_ge_threshold={cand_n}; reason={reason}; threshold={thr}"
                add_issue(key, split, "legacy_labels", r["index"], "unmatched_legacy_box", detail)
                legacy_rows_out.append({
                    "page": key, "split": split, "index": r["index"], "status": "unmatched",
                    "matched_label_index": "", "iou": "",
                    "best_label_index": best_idx if best_idx is not None else "",
                    "best_iou": fmt(best_val), "candidates_ge_threshold": cand_n,
                    "conflict": fmt(cand_n > 1),
                    "abnormal_coords": fmt(r["abnormal"]), "abnormal_detail": r["abnormal_detail"],
                    "duplicate_group": leg_dup_map.get(r["index"], ""),
                    "x1": fmt(r["x1"]), "y1": fmt(r["y1"]), "x2": fmt(r["x2"]), "y2": fmt(r["y2"]),
                })

        # 写 label_records.csv 与 unmatched_label
        page_unmatched_lab = []
        for r in lab_rows:
            mi = matched_lab.get(r["index"])
            if mi is not None:
                u_idx, u_iou = mi
                label_rows_out.append({
                    "page": key, "split": split, "page_status": "ok", "index": r["index"],
                    "status": "matched", "matched_legacy_index": u_idx, "iou": fmt(u_iou),
                    "best_legacy_index": u_idx, "best_iou": fmt(u_iou),
                    "candidates_ge_threshold": cand_lab.get(r["index"], 0),
                    "conflict": fmt(cand_lab.get(r["index"], 0) > 1),
                    "has_text": fmt(r["has_text"]), "text_len": r["text_len"],
                    "abnormal_coords": fmt(r["abnormal"]), "abnormal_detail": r["abnormal_detail"],
                    "duplicate_group": lab_dup_map.get(r["index"], ""),
                    "x1": fmt(r["x1"]), "y1": fmt(r["y1"]), "x2": fmt(r["x2"]), "y2": fmt(r["y2"]),
                })
            else:
                cand_n = cand_lab.get(r["index"], 0)
                if not r["usable"]:
                    best_idx, best_val = None, None
                else:
                    best_idx, best_val = best_against(r, leg_rows)
                if not r["usable"]:
                    reason = "invalid_coords"
                elif not leg_rows:
                    reason = "no_legacy_boxes"
                elif cand_n > 0:
                    reason = "candidate_taken_by_higher_iou"
                else:
                    reason = "below_threshold"
                urow = {
                    "page": key, "split": split, "label_index": r["index"], "reason": reason,
                    "best_legacy_index": best_idx if best_idx is not None else "",
                    "best_iou": fmt(best_val), "candidates_ge_threshold": cand_n,
                    "has_text": fmt(r["has_text"]), "text_len": r["text_len"],
                    "x1": fmt(r["x1"]), "y1": fmt(r["y1"]), "x2": fmt(r["x2"]), "y2": fmt(r["y2"]),
                }
                unmatched_label_rows.append(urow)
                page_unmatched_lab.append(urow)
                detail = (f"best_iou={best_val:.6f}" if best_val is not None else "no usable counterpart") \
                    + f"; candidates_ge_threshold={cand_n}; reason={reason}; threshold={thr}; has_text={fmt(r['has_text'])}"
                add_issue(key, split, "label_json", r["index"], "unmatched_label_record", detail)
                label_rows_out.append({
                    "page": key, "split": split, "page_status": "ok", "index": r["index"],
                    "status": "unmatched", "matched_legacy_index": "", "iou": "",
                    "best_legacy_index": best_idx if best_idx is not None else "",
                    "best_iou": fmt(best_val), "candidates_ge_threshold": cand_n,
                    "conflict": fmt(cand_n > 1),
                    "has_text": fmt(r["has_text"]), "text_len": r["text_len"],
                    "abnormal_coords": fmt(r["abnormal"]), "abnormal_detail": r["abnormal_detail"],
                    "duplicate_group": lab_dup_map.get(r["index"], ""),
                    "x1": fmt(r["x1"]), "y1": fmt(r["y1"]), "x2": fmt(r["x2"]), "y2": fmt(r["y2"]),
                })

        # matched_pairs.csv
        for i in sorted(matched_leg):
            j, v = matched_leg[i]
            rb = lab_rows[j]
            matched_rows.append({
                "page": key, "split": split, "legacy_index": i, "label_index": j,
                "iou": fmt(v), "label_has_text": fmt(rb["has_text"]),
                "label_text_len": rb["text_len"],
                "legacy_candidates": cand_leg.get(i, 0),
                "label_candidates": cand_lab.get(j, 0),
                "conflict": fmt(cand_leg.get(i, 0) > 1 or cand_lab.get(j, 0) > 1),
            })

        n_leg = len(leg_rows)
        n_lab = len(lab_rows)
        n_with = sum(1 for r in lab_rows if r["has_text"])
        n_empty = n_lab - n_with
        n_match = len(matched_leg)
        n_unm_leg = n_leg - n_match
        n_unm_lab = n_lab - n_match
        diff = n_leg - n_lab
        leg_abn = sum(1 for r in leg_rows if r["abnormal"])
        lab_abn = sum(1 for r in lab_rows if r["abnormal"])

        if diff != 0:
            flags.append("count_diff")
            add_issue(key, split, "page", None, "count_diff",
                      f"legacy_boxes={n_leg} label_records={n_lab} diff={diff:+d}")
        if leg_abn:
            flags.append("legacy_abnormal_coords")
        if lab_abn:
            flags.append("label_abnormal_coords")
        if leg_dups:
            flags.append("legacy_duplicate_box")
        if lab_dups:
            flags.append("label_duplicate_box")
        if n_empty:
            flags.append("all_text_empty" if n_with == 0 else "empty_text")
        if n_unm_leg:
            flags.append("unmatched_legacy")
        if n_unm_lab:
            flags.append("unmatched_label")
        if conflict_pair_count:
            flags.append("conflict")

        page_row = {
            "key": key, "status": "ok", "split": split, "image_file": image_name,
            "legacy_file": legacy_name, "label_name": label_name, **counts,
            "legacy_boxes": n_leg, "label_records": n_lab,
            "label_with_text": n_with, "label_empty_text": n_empty,
            "count_diff": diff, "matched_pairs": n_match,
            "unmatched_legacy": n_unm_leg, "unmatched_label": n_unm_lab,
            "conflict_pairs": conflict_pair_count,
            "legacy_abnormal": leg_abn, "label_abnormal": lab_abn,
            "legacy_dup_extra": leg_dup_extra, "label_dup_extra": lab_dup_extra,
            "flags": ";".join(flags), "note": "; ".join(note_parts),
        }
        page_rows.append(page_row)
        page_meta[key] = {
            "status": "ok", "split": split, "display": image_name, "flags": flags,
            "legacy_boxes": n_leg, "label_records": n_lab, "label_with_text": n_with,
            "label_empty_text": n_empty, "diff": diff, "matched": n_match,
            "unmatched_leg": n_unm_leg, "unmatched_lab": n_unm_lab,
            "conflict_pairs": conflict_pair_count, "legacy_abnormal": leg_abn,
            "label_abnormal": lab_abn, "legacy_dup_extra": leg_dup_extra,
            "label_dup_extra": lab_dup_extra,
            "unmatched_leg_indices": [int(u["legacy_index"]) for u in page_unmatched_leg],
            "unmatched_lab_indices": [int(u["label_index"]) for u in page_unmatched_lab],
            "unmatched_leg_detail": [
                {"legacy_index": u["legacy_index"], "best_label_index": u["best_label_index"],
                 "best_iou": u["best_iou"]} for u in page_unmatched_leg
            ],
            "unmatched_lab_detail": [
                {"label_index": u["label_index"], "best_legacy_index": u["best_legacy_index"],
                 "best_iou": u["best_iou"], "has_text": u["has_text"], "text_len": u["text_len"]}
                for u in page_unmatched_lab
            ],
        }
        st = split_totals[split]
        st["pages"] += 1
        st["legacy_boxes"] += n_leg
        st["label_records"] += n_lab
        st["label_with_text"] += n_with
        st["label_empty_text"] += n_empty
        st["matched_pairs"] += n_match
        st["unmatched_legacy"] += n_unm_leg
        st["unmatched_label"] += n_unm_lab
        st["conflict_pairs"] += conflict_pair_count
        st["legacy_abnormal"] += leg_abn
        st["label_abnormal"] += lab_abn
        st["legacy_dup_extra"] += leg_dup_extra
        st["label_dup_extra"] += lab_dup_extra

    # ---------- 写 CSV ----------
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for fname, rows, fields in (
        ("pages.csv", page_rows, PAGE_FIELDS),
        ("legacy_boxes.csv", legacy_rows_out, LEGACY_FIELDS),
        ("label_records.csv", label_rows_out, LABEL_FIELDS),
        ("matched_pairs.csv", matched_rows, MATCH_FIELDS),
        ("unmatched_legacy.csv", unmatched_legacy_rows, UNMATCHED_LEGACY_FIELDS),
        ("unmatched_label.csv", unmatched_label_rows, UNMATCHED_LABEL_FIELDS),
        ("conflicts.csv", conflict_rows, CONFLICT_FIELDS),
        ("issues.csv", issue_rows, ISSUE_FIELDS),
        ("ambiguous_names.csv", ambiguous_rows, AMBIGUOUS_FIELDS),
    ):
        p = out_dir / fname
        write_csv(p, rows, fields)
        outputs[fname] = {"rows": len(rows), "path": str(p).replace("\\", "/")}

    # ---------- 汇总统计 ----------
    ok_pages = [r for r in page_rows if r["status"] == "ok"]
    label_only_pages = [r for r in page_rows if r["status"] == "label_only"]
    ambiguous_keys = [r for r in page_rows if r["status"] == "ambiguous_name"]
    other_bad_pages = [r for r in page_rows if r["status"] not in ("ok", "label_only", "ambiguous_name")]

    n_pages = len(ok_pages)
    tot_leg = sum(r["legacy_boxes"] for r in ok_pages)
    tot_lab = sum(r["label_records"] for r in ok_pages)
    tot_with = sum(r["label_with_text"] for r in ok_pages)
    tot_empty = sum(r["label_empty_text"] for r in ok_pages)
    tot_matched = len(matched_rows)
    tot_unm_leg = len(unmatched_legacy_rows)
    tot_unm_lab = len(unmatched_label_rows)
    tot_conflict_pairs = len(conflict_rows)
    matched_empty = sum(1 for r in matched_rows if r["label_has_text"] == "no")
    matched_with_text = tot_matched - matched_empty
    ious = [float(r["iou"]) for r in matched_rows]
    ious_sorted = sorted(ious)
    def median(vals):
        if not vals:
            return None
        n = len(vals)
        return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0
    ok_keys = {p["key"] for p in ok_pages}
    tot_conflict_leg_boxes = sum(
        1 for r in legacy_rows_out
        if r["page"] in ok_keys and int(r["candidates_ge_threshold"] or 0) > 1
    )
    tot_conflict_lab_boxes = sum(
        1 for r in label_rows_out
        if r.get("page_status") == "ok" and int(r["candidates_ge_threshold"] or 0) > 1
    )

    # 页级 flag 统计
    flag_counts = Counter()
    for r in page_rows:
        if r["flags"]:
            for f in str(r["flags"]).split(";"):
                if f:
                    flag_counts[f] += 1

    anomalous_pages = []
    for r in page_rows:
        if r["flags"]:
            anomalous_pages.append({
                "page": r["key"], "display": r["image_file"] or r["label_name"] or r["key"],
                "split": r["split"], "status": r["status"],
                "flags": [f for f in str(r["flags"]).split(";") if f],
            })

    # 数量差页
    count_diff_rows = []
    for r in ok_pages:
        if r["count_diff"] != 0:
            pm = page_meta[r["key"]]
            count_diff_rows.append({
                "page": r["key"], "display": r["image_file"], "split": r["split"],
                "legacy_boxes": r["legacy_boxes"], "label_records": r["label_records"],
                "diff_legacy_minus_label": r["count_diff"],
                "matched_pairs": r["matched_pairs"],
                "unmatched_legacy": r["unmatched_legacy"],
                "unmatched_label": r["unmatched_label"],
                "unmatched_legacy_indices": pm["unmatched_leg_indices"],
                "unmatched_label_indices": pm["unmatched_lab_indices"],
            })
    count_diff_rows.sort(key=lambda d: (-abs(d["diff_legacy_minus_label"]), page_sort_key(d["page"])))

    # 空文本
    empty_pages = []
    empty_all_pages = []
    for r in ok_pages:
        if r["label_empty_text"]:
            item = {"page": r["key"], "display": r["image_file"], "split": r["split"],
                    "empty_text": r["label_empty_text"], "label_records": r["label_records"]}
            empty_pages.append(item)
            if r["label_with_text"] == 0:
                empty_all_pages.append(item)
    empty_top = sorted(empty_pages, key=lambda d: (-d["empty_text"], page_sort_key(d["page"])))[:10]

    # 空文本示例（来自 label_records.csv 中的 ok 页，已匹配的附上匹配框索引）
    empty_examples = []
    for r in label_rows_out:
        if r.get("page_status") == "ok" and r["has_text"] == "no":
            empty_examples.append({
                "page": r["page"], "split": r["split"], "label_index": int(r["index"]),
                "matched_legacy_index": r["matched_legacy_index"],
                "matched_iou": r["iou"], "text_len": int(r["text_len"]),
            })
            if len(empty_examples) >= 10:
                break

    # 重复框汇总
    leg_dup_groups = [g for g in duplicate_groups_all if g["source"] == "legacy_labels"]
    lab_dup_groups = [g for g in duplicate_groups_all if g["source"] == "label_json"]
    dup_summary = {
        "definition": f"same page & same source, pairwise IoU >= {dup_iou}",
        "legacy_labels": {
            "groups": len(leg_dup_groups),
            "extra_boxes": sum(g["size"] - 1 for g in leg_dup_groups),
            "involved_boxes": sum(g["size"] for g in leg_dup_groups),
            "pages": sorted({g["page"] for g in leg_dup_groups}, key=page_sort_key),
            "examples": leg_dup_groups[:10],
        },
        "label_json": {
            "groups": len(lab_dup_groups),
            "extra_boxes": sum(g["size"] - 1 for g in lab_dup_groups),
            "involved_boxes": sum(g["size"] for g in lab_dup_groups),
            "pages": sorted({g["page"] for g in lab_dup_groups}, key=page_sort_key),
            "examples": lab_dup_groups[:10],
        },
    }

    # 分 split 汇总
    per_split = {}
    for sp, c in split_totals.items():
        per_split[sp] = {k: int(v) for k, v in sorted(c.items())}

    # 169.jpg 专项
    case_169 = None
    key169 = key_of("169.jpg")
    if key169 in page_meta:
        pm = page_meta[key169]
        sp = pm.get("split", "")
        st = split_totals.get(sp, Counter())
        split_diff_pages = [r["key"] for r in ok_pages
                            if r["split"] == sp and r["count_diff"] != 0]
        split_diff_total = int(st.get("legacy_boxes", 0) - st.get("label_records", 0))
        if pm.get("status") == "ok":
            case_169 = {
                "page": pm["display"], "key": key169, "split": sp,
                "legacy_boxes": pm["legacy_boxes"],
                "label_coord_records": pm["label_records"],
                "diff_legacy_minus_label": pm["diff"],
                "label_with_text": pm["label_with_text"],
                "label_empty_text": pm["label_empty_text"],
                "matched_pairs": pm["matched"],
                "unmatched_legacy_count": pm["unmatched_leg"],
                "unmatched_legacy_indices": pm["unmatched_leg_indices"],
                "unmatched_legacy_detail": pm["unmatched_leg_detail"],
                "unmatched_label_count": pm["unmatched_lab"],
                "unmatched_label_indices": pm["unmatched_lab_indices"],
                "unmatched_label_detail": pm["unmatched_lab_detail"],
                "iou_threshold": thr,
                "split_context": {
                    "split": sp,
                    "legacy_boxes": int(st.get("legacy_boxes", 0)),
                    "label_coord_records": int(st.get("label_records", 0)),
                    "diff_legacy_minus_label": split_diff_total,
                    "pages_with_count_diff": split_diff_pages,
                },
                "note": (
                    f"169.jpg 检测标签 {pm['legacy_boxes']} 行、Label.json 带坐标记录 {pm['label_records']} 条，"
                    f"数量差 {pm['diff']:+d}（legacy - label）；按 IoU>={thr} 一对一匹配 {pm['matched']} 对，"
                    f"未匹配 legacy {pm['unmatched_leg']} 个（索引 {pm['unmatched_leg_indices']}）、"
                    f"未匹配 label {pm['unmatched_lab']} 条（索引 {pm['unmatched_lab_indices']}）；"
                    f"{sp} 划分合计 legacy {int(st.get('legacy_boxes', 0))} 框 / label {int(st.get('label_records', 0))} 条，"
                    f"差 {split_diff_total:+d}，该划分内存在数量差的页面：{split_diff_pages}。"
                    "此页差异需人工确认哪一侧正确，工具未修改任何标签。"
                ),
            }
        else:
            case_169 = {"page": key169, "status": pm.get("status"), "flags": pm.get("flags", [])}

    # 分母与 rates
    denominators = {
        "pages_total_keys": len(all_keys),
        "pages_auto_reconciled": n_pages,
        "pages_label_only": len(label_only_pages),
        "pages_ambiguous_name": len(ambiguous_keys),
        "pages_other_incomplete": len(other_bad_pages),
        "image_files": len(image_entries),
        "legacy_label_files": len(legacy_entries),
        "label_json_records_total": len(label_records),
        "label_json_records_matched_pages": len(ok_pages),
        "legacy_boxes_total": tot_leg,
        "label_coordinate_records_total": tot_lab,
        "label_coordinate_records_all_label_json_pages": sum(len(r["records"]) for r in label_records),
        "matched_pairs": tot_matched,
        "unmatched_legacy_boxes": tot_unm_leg,
        "unmatched_label_records": tot_unm_lab,
        "conflict_candidate_pairs": tot_conflict_pairs,
    }
    rates = [
        rate_obj("legacy_box_match_rate", tot_matched, tot_leg,
                 "matched_pairs / legacy boxes on auto-reconciled pages"),
        rate_obj("label_record_match_rate", tot_matched, tot_lab,
                 "matched_pairs / Label.json coordinate records on auto-reconciled pages"),
        rate_obj("label_text_present_rate", tot_with, tot_lab,
                 "records with non-empty stripped meta.text / Label.json coordinate records"),
        rate_obj("label_text_empty_rate", tot_empty, tot_lab,
                 "records with empty meta.text / Label.json coordinate records"),
        rate_obj("matched_text_present_rate", matched_with_text, tot_matched,
                 "matched pairs whose label text is non-empty / matched_pairs"),
        rate_obj("matched_text_empty_rate", matched_empty, tot_matched,
                 "matched pairs whose label text is empty / matched_pairs"),
        rate_obj("page_exact_count_agreement_rate", sum(1 for r in ok_pages if r["count_diff"] == 0), n_pages,
                 "pages with legacy_boxes == label_records / auto-reconciled pages"),
        rate_obj("page_any_conflict_rate", sum(1 for r in ok_pages if r["conflict_pairs"] > 0), n_pages,
                 "pages with >=1 multi-candidate conflict pair / auto-reconciled pages"),
    ]

    # 未解决项
    unresolved = [
        f"数量差：{len(count_diff_rows)}/{n_pages} 页 legacy 框数与 Label.json 坐标记录数不一致；"
        "需人工判断哪一侧为准，本工具未改动任何标签。",
        f"未匹配：legacy {tot_unm_leg}/{tot_leg} 框、Label.json {tot_unm_lab}/{tot_lab} 条记录在 IoU>={thr} "
        "一对一贪心匹配下未配对；见 unmatched_legacy.csv / unmatched_label.csv。",
        f"候选冲突：{tot_conflict_pairs} 对候选关系涉及多候选（legacy 框 {tot_conflict_leg_boxes} 个、"
        f"label 记录 {tot_conflict_lab_boxes} 个）；见 conflicts.csv，需人工确认归属。",
        f"空文本：{tot_empty}/{tot_lab} 条 Label.json 记录无转录文本，分布在 {len(empty_pages)} 页"
        f"（其中整页全空 {len(empty_all_pages)} 页）；见 issues.csv 的 empty_text 行。",
        f"重复框：legacy {len(leg_dup_groups)} 组/{sum(g['size']-1 for g in leg_dup_groups)} 个多余框，"
        f"Label.json {len(lab_dup_groups)} 组/{sum(g['size']-1 for g in lab_dup_groups)} 个多余框；"
        "是否去重及去重后的类别/文本保留需人工决定。",
        f"坐标异常：legacy {sum(1 for r in ok_pages if r['legacy_abnormal'])} 页/"
        f"{sum(r['legacy_abnormal'] for r in ok_pages)} 条，Label.json "
        f"{sum(1 for r in ok_pages if r['label_abnormal'])} 页/{sum(r['label_abnormal'] for r in ok_pages)} 条；"
        "见 issues.csv 的 abnormal_coords 行。",
        f"Label.json 多出 {len(label_only_pages)} 条不在 raw/images 的记录（label_only 页）："
        f"{[r['label_name'] for r in label_only_pages]}；其中含框的为 "
        f"{[r['label_name'] for r in label_only_pages if r['label_records']] or '无'}，"
        "已排除出 581 页对账分母，归属需确认。",
        f"同名歧义组：{len(ambiguous_keys)}（按 casefold 文件名主干）；当前数据未发现同名歧义。"
        if len(ambiguous_keys) == 0 else
        f"同名歧义组：{len(ambiguous_keys)}；已列在 ambiguous_names.csv 并排除自动对账。",
    ]

    summary = {
        "tool": "src/audit_legacy_text.py",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "read-only diagnosis; no training labels modified or generated; no raw text or images emitted",
        "parameters": {
            "iou_threshold": thr,
            "duplicate_iou_threshold": dup_iou,
            "coord_tolerance": TOL,
            "matching": "one-to-one greedy; candidate pairs IoU >= threshold; sort by IoU desc, tie-break (legacy_index, label_index)",
            "name_matching": "case-insensitive original filename stem (Path(name).stem.casefold()); collisions excluded and listed",
            "label_json_rule": "last non-cancelled annotation; result items with numeric 'x' in value; coordinates /100 to [0,1]; text from meta.text; empty if stripped length == 0",
            "duplicate_rule": "same page & same source; pairwise IoU >= duplicate_iou_threshold; connected components are groups; extra_boxes = sum(size-1)",
            "legacy_coords_rule": "YOLO class cx cy w h -> x1=cx-w/2, y1=cy-h/2, x2=cx+w/2, y2=cy+h/2",
        },
        "inputs": {
            "images": str(images_root).replace("\\", "/"),
            "legacy_labels": str(legacy_root).replace("\\", "/"),
            "label_json": str(label_json_path).replace("\\", "/"),
        },
        "denominators": denominators,
        "counts": {
            "pages_auto_reconciled": n_pages,
            "pages_label_only": len(label_only_pages),
            "pages_ambiguous_name": len(ambiguous_keys),
            "pages_other_incomplete": len(other_bad_pages),
            "legacy_label_files": len(legacy_entries),
            "image_files": len(image_entries),
            "label_json_records": len(label_records),
            "legacy_boxes": tot_leg,
            "label_coordinate_records": tot_lab,
            "label_with_text": tot_with,
            "label_empty_text": tot_empty,
            "matched_pairs": tot_matched,
            "unmatched_legacy_boxes": tot_unm_leg,
            "unmatched_label_records": tot_unm_lab,
            "conflict_candidate_pairs": tot_conflict_pairs,
            "conflict_legacy_boxes": tot_conflict_leg_boxes,
            "conflict_label_records": tot_conflict_lab_boxes,
            "legacy_abnormal_records": sum(r["legacy_abnormal"] for r in ok_pages),
            "label_abnormal_records": sum(r["label_abnormal"] for r in ok_pages),
            "legacy_duplicate_extra_boxes": sum(g["size"] - 1 for g in leg_dup_groups),
            "label_duplicate_extra_boxes": sum(g["size"] - 1 for g in lab_dup_groups),
            "matched_pairs_with_empty_text": matched_empty,
            "pages_with_count_diff": len(count_diff_rows),
            "pages_with_empty_text": len(empty_pages),
            "pages_all_text_empty": len(empty_all_pages),
            "pages_with_unmatched_legacy": sum(1 for r in ok_pages if r["unmatched_legacy"]),
            "pages_with_unmatched_label": sum(1 for r in ok_pages if r["unmatched_label"]),
            "pages_with_conflicts": sum(1 for r in ok_pages if r["conflict_pairs"]),
        },
        "per_split": per_split,
        "rates": rates,
        "matching": {
            "iou_threshold": thr,
            "matched_pairs": tot_matched,
            "iou_min": round(min(ious), 6) if ious else None,
            "iou_median": round(median(ious_sorted), 6) if ious else None,
            "iou_mean": round(sum(ious) / len(ious), 6) if ious else None,
            "iou_max": round(max(ious), 6) if ious else None,
            "unmatched_legacy": tot_unm_leg,
            "unmatched_label": tot_unm_lab,
            "conflict_candidate_pairs": tot_conflict_pairs,
        },
        "duplicates": dup_summary,
        "empty_text": {
            "definition": "Label.json meta.text stripped length == 0 (content never emitted)",
            "records": tot_empty,
            "denominator_label_records": tot_lab,
            "pages": len(empty_pages),
            "pages_all_empty": empty_all_pages,
            "top_pages": empty_top,
            "examples": empty_examples,
        },
        "page_count_differences": count_diff_rows,
        "case_169": case_169,
        "anomalous_pages": anomalous_pages,
        "flag_counts": dict(sorted(flag_counts.items())),
        "unresolved": unresolved,
        "checks": {
            "matched_plus_unmatched_legacy_equals_legacy_total": (tot_matched + tot_unm_leg == tot_leg),
            "matched_plus_unmatched_label_equals_label_total": (tot_matched + tot_unm_lab == tot_lab),
            "with_text_plus_empty_equals_label_total": (tot_with + tot_empty == tot_lab),
            "split_legacy_sum_equals_total": (sum(v.get("legacy_boxes", 0) for v in per_split.values()) == tot_leg),
            "split_label_sum_equals_total": (sum(v.get("label_records", 0) for v in per_split.values()) == tot_lab),
            "ok_pages_plus_others_equals_all_keys":
                (n_pages + len(label_only_pages) + len(ambiguous_keys) + len(other_bad_pages) == len(all_keys)),
        },
        "outputs": outputs,
        "summary_json": str((out_dir / "summary.json")).replace("\\", "/"),
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    outputs["summary.json"] = {"rows": 1, "path": summary["summary_json"]}

    # ---------- 控制台摘要（不输出原始文本） ----------
    print(f"只读对账完成，输出目录：{out_dir}")
    print(f"页面：自动对账 {n_pages} 页；label_only {len(label_only_pages)} 页；同名歧义 {len(ambiguous_keys)} 组；其他不完整 {len(other_bad_pages)} 页")
    print(f"legacy 框：{tot_leg}；Label.json 带坐标记录：{tot_lab}（有文本 {tot_with} / 空文本 {tot_empty}）")
    print(f"一对一匹配（IoU>={thr}）：{tot_matched} 对；未匹配 legacy {tot_unm_leg} 框；未匹配 label {tot_unm_lab} 条")
    print(f"冲突候选对 {tot_conflict_pairs}；数量差页 {len(count_diff_rows)}；异常坐标 legacy {sum(r['legacy_abnormal'] for r in ok_pages)} / label {sum(r['label_abnormal'] for r in ok_pages)}")
    print(f"重复框（同源同页 IoU>={dup_iou}）：legacy {len(leg_dup_groups)} 组 / 多余 {sum(g['size']-1 for g in leg_dup_groups)} 框；label {len(lab_dup_groups)} 组 / 多余 {sum(g['size']-1 for g in lab_dup_groups)} 条")
    print(f"各 split：{json.dumps(per_split, ensure_ascii=False)}")
    if case_169 and case_169.get("legacy_boxes") is not None:
        print(f"169.jpg：legacy {case_169['legacy_boxes']} 行 vs label {case_169['label_coord_records']} 条（差 {case_169['diff_legacy_minus_label']:+d}）；"
              f"匹配 {case_169['matched_pairs']} 对；未匹配 legacy 索引 {case_169['unmatched_legacy_indices']}，未匹配 label 索引 {case_169['unmatched_label_indices']}；"
              f"test 划分合计 {case_169['split_context']['legacy_boxes']} vs {case_169['split_context']['label_coord_records']}")
    for fname, meta in outputs.items():
        print(f"  {fname}: {meta['rows']} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
