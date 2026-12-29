#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pick_coldstart.py —— 封存锁定测试集 + 分层抽取冷启动集
========================================================
这个脚本承担项目里两个「事后改不回来」的动作，所以必须由代码执行、留痕：

  【A】封存锁定测试集（58 张）
      从实验3 原本的 test 集里取出，复制到 data/test_locked/，
      并生成 hash_manifest.json（每张图的 sha256 + 尺寸 + 框数）。
      从此训练脚本只读 data/versions/ 下的清单，永远不碰 test_locked。

  【B】分层抽取冷启动集（30 张）
      抽样本该是随机的，但冷启动集不能纯随机 —— 因为它的任务是
      「用最少的张数覆盖最多的成像面貌」，而纯随机是平均撒钱，会漏掉长尾。

      这叫 **分层抽样（stratified sampling）**：
      先按客观可测的维度把池子切层，再按配额从每层抽。

      分层维度（都是脚本能算的，不靠肉眼）：
        1. 清晰度 = 图像拉普拉斯方差（越大越锐）
        2. 亮度   = 灰度均值（越小越暗）
        3. 分辨宽度 = 主流水印宽 600 的图不能占满

      第四个人眼维度（倾斜 / 背景杂乱）算不出来，
      靠生成的 contact sheet 拼图由人复核 —— 见 reports/figures/。

用法：
  python src/pick_coldstart.py              # 干跑，只打印配额不落盘
  python src/pick_coldstart.py --write      # 真正执行
  python src/pick_coldstart.py --write --seed 42
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# 分层配额表：清晰度档 × 亮度档 → 抽几张
# 为什么这样分，见 docs/抽样设计.md
# ---------------------------------------------------------------------------
# 清晰度档（Laplacian 方差阈值，依据 523 张池子的四分位定）
SHARP_BINS = [("blur", 0.0, 150.0), ("mid", 150.0, 1000.0), ("sharp", 1000.0, 1e9)]
# 亮度档（灰度均值阈值）
BRIGHT_BINS = [("dark", 0.0, 140.0), ("normal", 140.0, 195.0), ("bright", 195.0, 1e9)]

# 配额 = 每档的「向长尾倾斜」结果，总 30
# 倾斜理由：模糊档在池里只占 24%，但模型在这档最容易崩，
#          冷启动集给 30% 名额属于「重要性采样」，花一样预算买更致命的信息。
#
# ⚠️ 配额必须服从池子的物理现实：(blur, bright) 这一层库存为 0。
#    这不是巧合 —— 模糊多半来自光线不足或手抖，而过曝的图边缘反而更锐。
#    遇到空层不能硬抽，要把它并入同一清晰度档的 normal 层。
QUOTA = {
    ("blur", "dark"): 4, ("blur", "normal"): 5, ("blur", "bright"): 0,   # 9
    ("mid", "dark"): 3, ("mid", "normal"): 4, ("mid", "bright"): 2,      # 9
    ("sharp", "dark"): 3, ("sharp", "normal"): 7, ("sharp", "bright"): 2,  # 12
}
TARGET_TOTAL = sum(QUOTA.values())  # 30

# 软约束：主流宽度（600px）最多占多少张，逼迫大图进样本
MAX_MAINSTREAM_WIDTH = 15
MAINSTREAM_WIDTH = 600


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gray(p: Path):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def bucket(value: float, bins) -> str:
    for name, lo, hi in bins:
        if lo <= value < hi:
            return name
    return bins[-1][0]


# ---------------------------------------------------------------------------
# 指标缓存（物化）
# ---------------------------------------------------------------------------
# 为什么要缓存：全量扫描 581 张要 34 秒（平均 58ms/张，最大单图 2000 万像素）。
# 而调配额是个「改一个数字就要重跑一遍」的动作 —— 不缓存的话，
# 每次试错都要重掏 34 秒，一天下来白等十几分钟。
#
# 做法：把量过的结果连「文件指纹」一起存下来。下次文件没变就直接读，
# 变了（改尺寸、换图）才重算。指纹用 size + mtime，比 sha256 快得多，
# 对「防止算错」这个目的足够 —— 防篡改是 hash_manifest 的活，不是这里的。
CACHE_PATH = ROOT / "data/cache/image_metrics.json"
_cache: dict | None = None
_cache_hit = 0
_cache_miss = 0
_USE_CACHE = True


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        if CACHE_PATH.exists():
            _cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        else:
            _cache = {}
    return _cache


def save_cache() -> None:
    if _cache is None:
        return
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(_cache, ensure_ascii=False), encoding="utf-8")


def measure(p: Path, use_cache: bool = True) -> dict:
    """量一张图的三个客观指标。读不到图就返回 None。"""
    global _cache_hit, _cache_miss
    key = str(p.relative_to(ROOT))
    st = p.stat()
    stamp = f"{st.st_size}-{int(st.st_mtime)}"

    cache = _load_cache()
    hit = cache.get(key)
    if use_cache and _USE_CACHE and hit and hit.get("stamp") == stamp:
        _cache_hit += 1
        return {k: hit[k] for k in ("sharpness", "brightness", "width", "height")}

    im = read_gray(p)
    if im is None:
        return None
    h, w = im.shape
    m = {
        "sharpness": float(cv2.Laplacian(im, cv2.CV_64F).var()),
        "brightness": float(im.mean()),
        "width": int(w),
        "height": int(h),
    }
    _cache_miss += 1
    cache[key] = {"stamp": stamp, **m}
    return m


# ---------------------------------------------------------------------------
# A. 封存锁定测试集
# ---------------------------------------------------------------------------
def lock_test_set(write: bool) -> dict:
    src_img = ROOT / "data/raw/images/test"
    src_lab = ROOT / "data/raw/legacy_labels/test"
    dst_img = ROOT / "data/test_locked/images"
    dst_lab = ROOT / "data/test_locked/labels"

    images = sorted(src_img.glob("*.jpg")) + sorted(src_img.glob("*.png"))
    if not images:
        print("  [跳过] 找不到实验3 的 test 集")
        return {}

    print(f"  待封存 {len(images)} 张")
    if not write:
        print("  [干跑] 未落盘")
        return {"n": len(images), "written": False}

    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lab.mkdir(parents=True, exist_ok=True)

    entries = []
    for p in images:
        shutil.copy2(p, dst_img / p.name)
        lb = src_lab / (p.stem + ".txt")
        n_boxes = 0
        if lb.exists():
            shutil.copy2(lb, dst_lab / lb.name)
            n_boxes = sum(1 for line in lb.read_text(encoding="utf-8").splitlines() if line.strip())
        m = measure(p)
        entries.append({
            "file": p.name,
            "sha256": sha256_of(p),
            "n_boxes": n_boxes,
            **(m or {}),
            "locked_at": "2026-11-03",
            "note": "仅用于评估；训练脚本禁止读取此目录",
        })

    manifest = {
        "version": "locked_test_v0",
        "n_images": len(entries),
        "n_boxes": sum(e["n_boxes"] for e in entries),
        "rule": "本目录一经封存不得增删；每次评估前后用 sha256 校验",
        "entries": entries,
    }
    (ROOT / "data/test_locked/hash_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  ✅ 已封存 {len(entries)} 张，框 {manifest['n_boxes']} 个，指纹清单已生成")
    return manifest


# ---------------------------------------------------------------------------
# B. 分层抽冷启动集
# ---------------------------------------------------------------------------
def collect_pool() -> list[dict]:
    """候选池 = 实验3 的 train + val（排除已封存的 test）。"""
    pool = []
    for split in ("train", "val"):
        d = ROOT / "data/raw/images" / split
        for p in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            m = measure(p)
            if m is None:
                continue
            pool.append({
                "file": p.name,
                "path": p,
                "split": split,
                **m,
                "sharp_bin": bucket(m["sharpness"], SHARP_BINS),
                "bright_bin": bucket(m["brightness"], BRIGHT_BINS),
            })
    return pool


def stratified_pick(pool: list[dict], seed: int) -> list[dict]:
    """按 QUOTA 逐层抽，层内优先在「主流宽度」与「非主流宽度」间交替取。"""
    rng = random.Random(seed)
    picked: list[dict] = []
    main_count = 0

    for (sbin, bbin), want in QUOTA.items():
        layer = [x for x in pool if x["sharp_bin"] == sbin and x["bright_bin"] == bbin]
        rng.shuffle(layer)
        # 层内按宽度分两组，交替取，避免整层都是 600px 宽的小图
        wide = [x for x in layer if x["width"] > MAINSTREAM_WIDTH]
        main = [x for x in layer if x["width"] <= MAINSTREAM_WIDTH]
        take = []
        while len(take) < want and (wide or main):
            if main_count >= MAX_MAINSTREAM_WIDTH and wide:
                # 主流宽度已到上限，只能从大图里取
                take.append(wide.pop(0))
            elif wide and (not main or len(take) % 2 == 0):
                take.append(wide.pop(0))
            elif main:
                take.append(main.pop(0))
                main_count += 1
            else:
                take.append(wide.pop(0))
        if len(take) < want:
            print(f"  [回填] 层 {sbin}/{bbin} 库存不足，缺 {want - len(take)} 张转入全局回填")
        picked.extend(take)

    # 回填：任何层抽不满时补齐总数，优先补长尾（糊的、暗的）
    if len(picked) < TARGET_TOTAL:
        chosen = {x["file"] for x in picked}
        spare = [x for x in pool if x["file"] not in chosen]
        spare.sort(key=lambda x: (x["sharp_bin"] != "blur", x["bright_bin"] != "dark"))
        need = TARGET_TOTAL - len(picked)
        picked.extend(spare[:need])
        print(f"  [回填] 全局补齐 {min(need, len(spare))} 张")

    return picked


# ---------------------------------------------------------------------------
# C. 生成 contact sheet（给肉眼复核第四维度）
# ---------------------------------------------------------------------------
def make_contact_sheet(picked: list[dict], out: Path, cols: int = 6) -> None:
    from PIL import Image, ImageDraw, ImageFont

    cell_w, cell_h, pad, bar = 210, 160, 8, 34
    rows = (len(picked) + cols - 1) // cols
    W = cols * (cell_w + pad) + pad
    H = rows * (cell_h + bar + pad) + pad + 40
    sheet = Image.new("RGB", (W, H), (250, 250, 250))
    draw = ImageDraw.Draw(sheet)

    font = None
    for fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        try:
            font = ImageFont.truetype(fp, 13)
            title_font = ImageFont.truetype(fp, 17)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
        title_font = font

    draw.text((pad, 8), f"冷启动集候选 {len(picked)} 张（按清晰度×亮度分层抽取）",
              fill=(30, 30, 30), font=title_font)

    for i, it in enumerate(picked):
        r, c = divmod(i, cols)
        x = pad + c * (cell_w + pad)
        y = 40 + pad + r * (cell_h + bar + pad)
        try:
            im = Image.open(it["path"]).convert("RGB")
            im.thumbnail((cell_w, cell_h))
            sheet.paste(im, (x + (cell_w - im.width) // 2, y + (cell_h - im.height) // 2))
        except Exception:  # noqa: BLE001
            draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(200, 60, 60))
        draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(160, 160, 160))
        draw.text((x + 2, y + cell_h + 2),
                  f"#{i+1:02d} {it['sharp_bin'][:2]}/{it['bright_bin'][:5]}",
                  fill=(20, 20, 20), font=font)
        draw.text((x + 2, y + cell_h + 17),
                  f"S{it['sharpness']:.0f} B{it['brightness']:.0f} W{it['width']}",
                  fill=(90, 90, 90), font=font)

    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"  ✅ 拼图已生成：{out.relative_to(ROOT)}  ({W}x{H})")


def main() -> int:
    import time
    t_start = time.time()

    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="真正落盘（默认干跑）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-cache", action="store_true", help="忽略缓存，强制重算全部指标")
    args = ap.parse_args()

    global _USE_CACHE
    _USE_CACHE = not args.no_cache

    print("=" * 68)
    print("【A】封存锁定测试集")
    lock_test_set(args.write)

    print()
    print("【B】分层抽冷启动集")
    pool = collect_pool()
    print(f"  候选池 {len(pool)} 张（实验3 train+val，已排除封存的 test）")
    picked = stratified_pick(pool, args.seed)

    for it in picked:
        it["tag"] = "长尾" if it["sharp_bin"] == "blur" or it["bright_bin"] != "normal" else "常规"

    from collections import Counter
    print(f"  实抽 {len(picked)} 张")
    print("  清晰度分布:", dict(Counter(x["sharp_bin"] for x in picked)))
    print("  亮度分布  :", dict(Counter(x["bright_bin"] for x in picked)))
    n_main = sum(1 for x in picked if x["width"] <= MAINSTREAM_WIDTH)
    print(f"  主流宽度(600px) 占 {n_main} 张 / 大图 {len(picked)-n_main} 张")

    def _report(t0: float) -> None:
        save_cache()
        tot = _cache_hit + _cache_miss
        rate = (_cache_hit / tot * 100) if tot else 0
        print(f"\n  指标扫描：命中缓存 {_cache_hit} / 实算 {_cache_miss} 张"
              f"（命中率 {rate:.0f}%），总耗时 {time.time() - t0:.1f}s")

    if not args.write:
        print("\n  [干跑] 未落盘。确认后用 --write 执行。")
        _report(t_start)
        return 0

    out_img = ROOT / "data/coldstart/images"
    out_lab = ROOT / "data/coldstart/labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lab.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, it in enumerate(picked, 1):
        cid = f"cs_{i:03d}"
        new_name = f"{cid}{it['path'].suffix}"
        shutil.copy2(it["path"], out_img / new_name)
        lb = ROOT / "data/raw/legacy_labels" / it["split"] / (it["path"].stem + ".txt")
        if lb.exists():
            shutil.copy2(lb, out_lab / f"{cid}.txt")
        rows.append({
            "cold_id": cid,
            "src_file": it["file"],
            "src_split": it["split"],
            "sharpness": round(it["sharpness"], 1),
            "sharp_bin": it["sharp_bin"],
            "brightness": round(it["brightness"], 1),
            "bright_bin": it["bright_bin"],
            "width": it["width"],
            "height": it["height"],
            "tag": it["tag"],
        })

    csv_path = ROOT / "data/coldstart/manifest_coldstart.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  ✅ 清单已生成：{csv_path.relative_to(ROOT)}")

    make_contact_sheet(picked, ROOT / "reports/figures/coldstart_contactsheet.png")
    _report(t_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
