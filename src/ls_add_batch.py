#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ls_add_batch.py —— 把一批图建成一个标注项目，并记录项目 id
==========================================================
为什么每批单独一个项目，而不是全塞进同一个：

  一轮迭代要算「这一批的标注耗时、漏标率」，还要能一键导出成 dv0.x。
  如果所有批次的图混在一个项目里，导出时就得手工筛，
  而"手工筛"是复现的天敌——第二次做同样的事，结果大概率不一样。
  一批一个项目，导出就是"整个项目导出"，没有筛选动作，也就没有出错空间。

用法：
    py src/ls_add_batch.py --title "计时对照·A纯手工" --dir data/timing/A/images
    py src/ls_add_batch.py --title "计时对照·B预标注" --dir data/timing/B/images
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ls_client import LSClient  # noqa: E402
from ls_setup import count_tasks, ensure_project, upload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "data/projects.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--dir", required=True, help="图片目录（相对项目根）")
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    img_dir = ROOT / args.dir
    files = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        print(f"❌ {img_dir} 里没有图片")
        return 1
    print(f"{args.title}：{len(files)} 张图")

    ls = LSClient.from_env()
    proj = ensure_project(ls, args.title, reset=args.reset)
    pid = proj["id"]

    before = count_tasks(ls, pid)
    if before >= len(files):
        print(f"  已有 {before} 个任务，跳过上传")
    else:
        upload(ls, pid, files)

    after = count_tasks(ls, pid)
    reg = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    reg[args.title] = {"project_id": pid, "n_images": len(files), "dir": args.dir}
    REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{args.title}  pid={pid}  任务 {after}/{len(files)}")
    print(f"打开：{ls.host}/projects/{pid}/data")
    return 0 if after >= len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
