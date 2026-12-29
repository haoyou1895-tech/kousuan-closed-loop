#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_dv1.py —— 生成 dv1.0：在 dv0.1 基础上并入「预标注验证」增量
=================================================================
这是第 3 项（数据资产化）转向第 4 项（进化与归因）的接缝。

为什么要单独写一个脚本，而不是重跑 export_dataset.py：
  因为「版本」不只是数据快照，它必须能回答三个问题：
    1. 这一版比上一版多了什么？（delta）
    2. 为什么加这些？（rationale —— 由归因结论驱动，不是随手加）
    3. 加进来的是谁标的？（provenance —— 人工确认过 vs 模型直出）

  重跑 export 只能得到一份"当前平铺状态"，答不出上面三问。
  版本链（parent → child）才是复现和归因的物理基础。

本版增量来源：
  8 张图、278 个框，全部经过「模型预标注 → 人工逐框确认」流程。
  这 8 张里人工共改动 8 次（删 8 个误检框），介入率 2.8%。

  它们被加进来的理由不是"数据太少"，而是归因结论指出的具体缺口：
  模型会把页眉标题（第1周）、页码（001）、邻页露出的半截算式当成题目。
  这三类都属于"页面边界干扰"，在 dv0.1 的 30 张里几乎不存在。
  所以这一轮补的是「边界负样本」，不是「更多同类正样本」。

用法：
    py src/make_dv1.py --version dv1.0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ls_client import LSClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VERSIONS = ROOT / "data/versions"
PARENT = "dv0.1"

# 增量来源：任务号 → (项目号, 原图路径)
# 34 号在 A 组项目（project 2），38~44 在 B 组项目（project 3）
DELTA_TASKS = {
    34: (2, "data/timing/A/images/tm_04_A.jpg"),
    38: (3, "data/timing/B/images/tm_01_B.jpg"),
    39: (3, "data/timing/B/images/tm_02_B.jpg"),
    40: (3, "data/timing/B/images/tm_03_B.jpg"),
    41: (3, "data/timing/B/images/tm_04_B.jpg"),
    42: (3, "data/timing/B/images/tm_05_B.jpg"),
    43: (3, "data/timing/B/images/tm_06_B.jpg"),
    44: (3, "data/timing/B/images/tm_07_B.jpg"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def ls_to_yolo(res: dict) -> str:
    v = res["value"]
    x, y = v["x"] / 100.0, v["y"] / 100.0
    w, h = v["width"] / 100.0, v["height"] / 100.0
    cx, cy = x + w / 2, y + h / 2
    clamp = lambda t: max(0.0, min(1.0, t))  # noqa: E731
    return f"0 {clamp(cx):.6f} {clamp(cy):.6f} {clamp(w):.6f} {clamp(h):.6f}"


def read_manifest(p: Path) -> list[dict]:
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="dv1.0")
    ap.add_argument("--parent", default=PARENT)
    args = ap.parse_args()

    out = VERSIONS / args.version
    src_ver = VERSIONS / args.parent
    if not src_ver.exists():
        print(f"[X] 父版本不存在：{src_ver}")
        return 1
    if out.exists():
        print(f"[X] 版本目录已存在：{out}\n    版本不可覆盖，这是纪律。")
        return 1

    for sub in ("images", "labels"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # ---------- 1. 继承父版本 ----------
    rows = []
    parent_rows = read_manifest(src_ver / "manifest.csv")
    for r in parent_rows:
        f = r["file"]
        shutil.copy2(src_ver / "images" / f, out / "images" / f)
        shutil.copy2(src_ver / "labels" / f.replace(".jpg", ".txt"),
                     out / "labels" / f.replace(".jpg", ".txt"))
        rows.append({**r, "source": "coldstart_manual",
                     "from_version": args.parent})
    print(f"继承 {args.parent}：{len(rows)} 张 / {sum(int(r['boxes']) for r in rows)} 框")

    # ---------- 2. 并入增量 ----------
    ls = LSClient.from_env()
    added, n_added_boxes = 0, 0
    for tid, (pid, rel) in DELTA_TASKS.items():
        task = ls.request("GET", f"/api/tasks/{tid}/")
        anns = [a for a in (task.get("annotations") or []) if not a.get("was_cancelled")]
        if not anns:
            print(f"  [!] 任务 {tid} 没有提交标注，跳过")
            continue
        results = [r for r in anns[0]["result"] if r.get("type") == "rectanglelabels"]
        if not results:
            print(f"  [!] 任务 {tid} 标注为空，跳过")
            continue

        src = ROOT / rel
        if not src.exists():
            print(f"  [!] 缺原图 {src}")
            continue
        stem = src.stem  # tm_04_A
        lines = [ls_to_yolo(r) for r in results]

        shutil.copy2(src, out / "images" / f"{stem}.jpg")
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")
        rows.append({
            "file": f"{stem}.jpg",
            "boxes": str(len(lines)),
            "sha256": sha256(src)[:16],
            "source": "prelabel_verified",
            "split": "train",
            "width": str(results[0].get("original_width", "")),
            "height": str(results[0].get("original_height", "")),
            "from_version": f"ls_task_{tid}",
        })
        added += 1
        n_added_boxes += len(lines)
        print(f"  + {stem}  {len(lines)} 框  (task {tid} / project {pid})")

    # ---------- 3. 写清单与训练清单 ----------
    fields = ["file", "boxes", "sha256", "source", "split", "width", "height",
              "from_version"]
    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # val 划分沿用父版本，保证 m0 与 m1 的对比口径完全一致
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] != "train"]
    (out / "train.txt").write_text(
        "\n".join((out / "images" / r["file"]).as_posix() for r in train) + "\n",
        encoding="utf-8")
    (out / "val.txt").write_text(
        "\n".join((out / "images" / r["file"]).as_posix() for r in val) + "\n",
        encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: train.txt\nval: val.txt\n"
        f"names:\n  0: formula_row\n", encoding="utf-8")

    # ---------- 4. 版本元信息 ----------
    pmeta = json.loads((src_ver / "version.json").read_text(encoding="utf-8"))
    meta = {
        "version": args.version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "parent": args.parent,
        "delta": {
            "images_added": added,
            "boxes_added": n_added_boxes,
            "source": "Label Studio 预标注 + 人工逐框确认",
            "human_edits": 8,
            "intervention_rate": 0.028,
        },
        "rationale": (
            "归因结论：误检全部来源于「页面边界干扰」——页眉标题（第1周）、"
            "页码（001）、邻页露出的半截算式。dv0.1 的冷启动集里这三类几乎缺失，"
            "模型因此学不到「什么不算题目」。本轮针对性补入含边界干扰的样本，"
            "而不是补齐同类正样本。"
        ),
        "counts": {
            "images": len(rows),
            "train": len(train),
            "val": len(val),
            "boxes": sum(int(r["boxes"]) for r in rows),
        },
        "label_scheme": pmeta.get("label_scheme", {"0": "formula_row"}),
        "code_commit": git_commit(),
        "note": "增量样本全部经人工确认，非模型直出；val 划分沿用父版本以保证可比",
    }
    (out / "version.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n已生成 {out}")
    print(f"  {meta['counts']['images']} 张（train {len(train)} / val {len(val)}），"
          f"框 {meta['counts']['boxes']} 个")
    print(f"  较 {args.parent} 增加 {added} 张 / {n_added_boxes} 框")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
