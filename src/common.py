#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common.py —— 全项目公共工具
================================
五个环节共用同一套口径，避免"训练用的规范化"和"评估用的规范化"不一致，
那是最常见的分数虚高来源。

包含：
  1. 配置加载（configs/task.yaml 为唯一真源）
  2. 文本规范化（按场景不同：算式去空格，票据保留空格）
  3. Label Studio 标注解析（旋转框 -> 轴对齐框）
  4. 数据集划分（按图片划分，杜绝同图泄漏）
  5. 指标：编辑距离 / CER / IoU
  6. 文件指纹（用于锁定测试集与去重）
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

# --------------------------------------------------------------------------- #
# 项目根目录：所有相对路径都以它为基准，避免"换台机器就跑不了"
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "task.yaml"


def load_config(path: Path | str | None = None) -> dict:
    """读取 task.yaml。每次调用都重新读，方便边调边改不用重启。"""
    p = Path(path) if path else CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_config()


def rel(p: Path | str) -> Path:
    """把相对路径解析到项目根目录下。"""
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)


# --------------------------------------------------------------------------- #
# 文本规范化
# --------------------------------------------------------------------------- #
# 全角/异体符号 -> 半角。票据里全角数字很常见（"１２３"），不统一会让 CER 虚高。
_FULLWIDTH_MAP = {
    "０": "0", "１": "1", "２": "2", "３": "3", "４": "4",
    "５": "5", "６": "6", "７": "7", "８": "8", "９": "9",
    "Ａ": "A", "Ｂ": "B", "Ｃ": "C", "Ｄ": "D", "Ｅ": "E",
    "：": ":", "．": ".", "，": ",", "／": "/", "－": "-",
    "＋": "+", "＝": "=", "％": "%", "＃": "#", "＠": "@",
    "（": "(", "）": ")", "　": " ",
    # 算式中常见的异体运算符
    "×": "*", "✕": "*", "∗": "*", "·": "*",
    "÷": "/", "∕": "/",
    "−": "-", "–": "-", "—": "-",
}


def normalize_text(text: str, scene: str = "ticket") -> str:
    """按场景规范化文本，训练与评估必须用同一个函数。

    scene="homework"：去掉所有空白（口算式中空格无意义）
    scene="ticket"  ：保留空格（中文排版里空格有语义）
    """
    if text is None:
        return ""
    t = str(text)
    rule = CFG["normalize"].get(scene, {})
    if rule.get("strip_whitespace"):
        t = "".join(ch for ch in t if not ch.isspace())
    if rule.get("fullwidth_to_halfwidth"):
        t = "".join(_FULLWIDTH_MAP.get(ch, ch) for ch in t)
    return t.strip()


# --------------------------------------------------------------------------- #
# 标注解析
# --------------------------------------------------------------------------- #
def rotated_box_to_aabb(cx_pct: float, cy_pct: float,
                        w_pct: float, h_pct: float,
                        angle_deg: float,
                        img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    """Label Studio 的旋转矩形 -> 轴对齐包围框（像素坐标）。

    Label Studio 存的坐标是相对百分比，旋转角绕框中心。
    YOLO 只能吃轴对齐框，所以取旋转后四角的外接矩形（会略微放大，属已知取舍）。
    """
    cx = cx_pct / 100.0 * img_w
    cy = cy_pct / 100.0 * img_h
    w = w_pct / 100.0 * img_w
    h = h_pct / 100.0 * img_h
    th = abs(angle_deg) * math.pi / 180.0
    aw = abs(w * math.cos(th)) + abs(h * math.sin(th))
    ah = abs(w * math.sin(th)) + abs(h * math.cos(th))
    x1, y1 = max(0.0, cx - aw / 2.0), max(0.0, cy - ah / 2.0)
    x2, y2 = min(float(img_w), cx + aw / 2.0), min(float(img_h), cy + ah / 2.0)
    return x1, y1, x2, y2


def extract_boxes(sample: dict, scene: str,
                  min_side_px: int = 6,
                  min_text_len: int = 0) -> List[dict]:
    """把一张图的标注整理成 [{label, x1,y1,x2,y2, text}]。

    sample 来自 Label Studio 导出的 JSON，需含 original_width/height 与 boxes。
    """
    img_w = int(sample["original_width"])
    img_h = int(sample["original_height"])
    out = []
    for b in sample.get("boxes", []):
        # 兼容两种字段命名：Label Studio 导出可能是 x/y/width/height（百分比）
        x = float(b.get("x", 0.0))
        y = float(b.get("y", 0.0))
        bw = float(b.get("width", 0.0))
        bh = float(b.get("height", 0.0))
        x1, y1, x2, y2 = rotated_box_to_aabb(
            x + bw / 2.0, y + bh / 2.0, bw, bh,
            float(b.get("rotation", 0.0)), img_w, img_h)
        if x2 - x1 < min_side_px or y2 - y1 < min_side_px:
            continue                       # 太小的框既检不出也认不清，直接丢弃
        out.append({
            "label": b.get("rectanglelabels", [b.get("label", "")])[0],
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "text": normalize_text(b.get("text", ""), scene),
        })
    out = [b for b in out if len(b["text"]) >= min_text_len]
    return out


# --------------------------------------------------------------------------- #
# 划分
# --------------------------------------------------------------------------- #
def split_items(items: List, ratios: Dict[str, float], seed: int = 42) -> Dict[str, List]:
    """按「图片」而非「框」划分，保证同一张图不会跨集合（否则同图泄漏，分数虚高）。"""
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    n = len(idx)
    n_train = int(round(n * ratios["train"]))
    return {
        "train": [items[i] for i in idx[:n_train]],
        "val":   [items[i] for i in idx[n_train:]],
    }


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def edit_distance(a: str, b: str) -> int:
    """Levenshtein 距离：把一个字符串改成另一个最少要动几个字符。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, gt: str) -> float:
    """字符错误率 CER = 编辑距离 / 标准答案长度。越低越好。"""
    if not gt:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, gt) / len(gt)


def box_iou(a: dict, b: dict) -> float:
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    return inter / (area_a + area_b - inter + 1e-9)


# --------------------------------------------------------------------------- #
# 文件指纹与磁盘工具
# --------------------------------------------------------------------------- #
def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    """文件内容指纹。用于：锁定测试集防篡改、反馈去重、样本溯源。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_dir(p: Path | str) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_images(folder: Path | str,
                exts=(".jpg", ".jpeg", ".png", ".bmp",
                      ".JPG", ".JPEG", ".PNG", ".BMP")) -> List[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix in exts)


def dump_json(obj, path: Path | str, indent: int = 2) -> None:
    p = ensure_dir(Path(path).parent) or Path(path)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def load_json(path: Path | str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# 安全闸：任何训练/调参脚本在读图片前都要过这一关
# --------------------------------------------------------------------------- #
def assert_not_locked_test(paths: List[Path]) -> None:
    """确认待读路径里没有锁定测试集。破了这条，全项目结论作废。"""
    locked = rel(CFG["split"]["locked_test_dir"]).resolve()
    for p in paths:
        try:
            p.resolve().relative_to(locked)
        except ValueError:
            continue
        raise RuntimeError(
            f"[禁止] 锁定测试集不得参与训练或调参：{p}\n"
            f"       它只允许被 src/eval.py 以只读方式打开。"
        )
