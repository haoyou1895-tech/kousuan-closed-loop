#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
import_exp3.py —— 把实验3 的影像资产导入本项目
==================================================
为什么要有这一步（而不是直接 cp 一下）：

  数据资产导入必须**留痕**。三个月后你要能回答"这一版模型到底用了哪些图"，
  靠的不是文件夹里有什么，而是一张带哈希的清单。所以这个脚本干三件事：

  1. 复制图片与旧标注，保留实验3 的 train/val/test 归属（provenance，来源可追溯）
  2. 给每张图算 sha256 指纹 —— 用于去重、防篡改、以及证明测试集没被换过
  3. 检测跨集合重复 —— 同一张图同时出现在 train 和 test 里，是最恶劣的数据泄漏

重要设计：**数据文件不动，版本靠清单表达**。
  这也是 DVC / 数据版本管理的通行做法 —— 数据集版本不是一个文件夹副本，
  而是一张"这一版包含哪些样本"的清单。后面 dv0.1 / dv0.2 都只是不同的清单。

用法：
  python src/import_exp3.py                  # 用默认源路径
  python src/import_exp3.py --src <路径>      # 指定源
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, ensure_dir, list_images, sha256_file  # noqa: E402

DEFAULT_SRC = Path("D:/...AAA学习/人工智能课程实训/实验3/exp3_ocr_yolo/data/yolo")
SPLITS = ("train", "val", "test")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="实验3 的 yolo 数据目录")
    ap.add_argument("--dst", default=str(ROOT / "data" / "raw"), help="导入目标")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if not src.exists():
        print(f"[错误] 源目录不存在：{src}")
        return 1

    img_root = ensure_dir(dst / "images")
    lbl_root = ensure_dir(dst / "legacy_labels")
    manifest: dict[str, dict] = {}
    per_split: Counter = Counter()

    for split in SPLITS:
        # 实验3 的图片被错放进了 labels/images/<split>，这里兼容两种布局
        img_dir = src / "labels" / "images" / split
        if not img_dir.exists():
            img_dir = src / "images" / split
        lbl_dir = src / "labels" / split
        if not img_dir.exists():
            print(f"[跳过] {split}：找不到图片目录")
            continue

        out_img = ensure_dir(img_root / split)
        out_lbl = ensure_dir(lbl_root / split)

        for img in list_images(img_dir):
            target = out_img / img.name
            if not target.exists():
                shutil.copy2(img, target)

            # 有同名标签就一起搬；没有也不报错（可能本来就漏标）
            lbl = lbl_dir / (img.stem + ".txt")
            if lbl.exists():
                tgt_lbl = out_lbl / lbl.name
                if not tgt_lbl.exists():
                    shutil.copy2(lbl, tgt_lbl)

            n_boxes = 0
            if lbl.exists():
                n_boxes = sum(1 for line in open(lbl, encoding="utf-8") if line.strip())

            manifest[img.name] = {
                "image_id": img.stem,
                "file": f"images/{split}/{img.name}",
                "exp3_split": split,
                "n_boxes": n_boxes,
                "sha256": sha256_file(target),
                "source": "exp3_ocr_yolo",
            }
            per_split[split] += 1

    # ---- 跨集合重复检测：这是最隐蔽也最致命的数据泄漏 ----
    hash_splits: dict[str, set] = {}
    for m in manifest.values():
        hash_splits.setdefault(m["sha256"], set()).add(m["exp3_split"])
    leaked = {h: s for h, s in hash_splits.items() if len(s) > 1}

    out = ROOT / "data" / "manifest_source.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "source": str(src),
            "total": len(manifest),
            "per_split": dict(per_split),
            "total_boxes": sum(m["n_boxes"] for m in manifest.values()),
            "cross_split_duplicates": len(leaked),
            "items": manifest,
        }, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print(f" 导入完成：{len(manifest)} 张")
    for s in SPLITS:
        print(f"   {s:<6} {per_split.get(s, 0):>4} 张")
    print(f"   标注框合计 {sum(m['n_boxes'] for m in manifest.values())} 个")
    print(f"   跨集合重复 {len(leaked)} 张", "← 有问题！" if leaked else "（无泄漏）")
    print(f" 清单已写入 {out.relative_to(ROOT)}")
    print("=" * 60)
    return 0 if not leaked else 2


if __name__ == "__main__":
    sys.exit(main())
