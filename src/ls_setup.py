#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ls_setup.py —— 建标注项目 + 把冷启动集 30 张图导进 Label Studio
=================================================================
为什么单独写成一个脚本，而不是在网页上点：

  作业第 1 项要求「标注平台只允许通过公开 API 交互」。
  建项目、导数据这两步如果靠手点，那么别人拿到你的仓库是**重建不出你的环境的**——
  他得猜你当时选了哪个模板、配了什么标签、哪些图属于哪一批。
  写成脚本之后，`py src/ls_setup.py` 一条命令就能从零复现一个一模一样的标注项目。

这就是「环境即代码」在本项目里的具体落点。

用法：
    py src/ls_setup.py            # 建项目（已存在则复用）
    py src/ls_setup.py --reset    # 删掉同名项目重建（会丢标注，慎用）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ls_client import LSClient  # noqa: E402
from set_token import upsert_env  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLD_DIR = ROOT / "data/coldstart/images"
PROJECT_TITLE = "口算作业·算式行检测"

# -----------------------------------------------------------------------------
# 标注界面配置（Label Studio 的 XML 协议）
# -----------------------------------------------------------------------------
# Image         : 显示图片
# RectangleLabels: 画矩形框，toName 指向上面那个 image
# Label value   : 必须和 configs/task.yaml 里的 labels.homework[].id 完全一致，
#                 否则导出的 YOLO 类别号会对不上 —— 这类不一致是最难查的 bug
LABEL_CONFIG = """<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="true"/>
  <RectangleLabels name="bbox" toName="image" strokeWidth="2">
    <Label value="formula_row" background="#FFA39E"/>
  </RectangleLabels>
</View>"""


def ensure_project(ls: LSClient, title: str, reset: bool = False) -> dict:
    """找到同名项目就复用，没有就新建。"""
    for p in ls.list_projects():
        if p["title"] == title:
            if reset:
                print(f"  删除旧项目 id={p['id']}（--reset）")
                ls.request("DELETE", f"/api/projects/{p['id']}/")
                break
            print(f"  复用已有项目 id={p['id']}")
            return p
    print("  新建项目…")
    proj = ls.create_project(title, LABEL_CONFIG)
    print(f"  已建 id={proj['id']}")
    return proj


def upload(ls: LSClient, pid: int, files: list[Path]) -> int:
    """把图片作为任务导入。

    为什么用上传而不是「本地存储 URL」：
      本地存储需要服务端开 LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED 并配 document root，
      多一层配置就多一处出错点。上传会把图复制进 Label Studio 自己的 media 目录，
      虽然多占一份空间，但迁移、备份、汇报截图都不会踩空路径。
    """
    url = f"{ls.host}/api/projects/{pid}/import"
    headers = {"Authorization": f"Bearer {ls.access_token()}"}

    ok = 0
    for i, f in enumerate(files, 1):
        with open(f, "rb") as fh:
            r = requests.post(url, headers=headers,
                              files=[("file", (f.name, fh, "image/jpeg"))],
                              timeout=180)
        if r.status_code in (200, 201):
            ok += 1
        else:
            print(f"  [!] {f.name} 失败 {r.status_code}: {r.text[:120]}")
        if i % 10 == 0:
            print(f"  已上传 {i}/{len(files)}")
    return ok


def count_tasks(ls: LSClient, pid: int) -> int:
    """数任务条数。

    1.23 的 /api/tasks/ 在部分配置下不再返回 count 字段（返回纯列表），
    改用项目详情里的 task_number 更稳 —— 这是服务端自己维护的计数。
    """
    return int(ls.get_project(pid).get("task_number") or 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="删掉同名项目重建")
    ap.add_argument("--skip-upload", action="store_true", help="只建项目，不导图")
    args = ap.parse_args()

    if not COLD_DIR.exists():
        print(f"❌ 找不到冷启动集目录：{COLD_DIR}")
        return 1

    files = sorted(p for p in COLD_DIR.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    print(f"冷启动集：{len(files)} 张")

    ls = LSClient.from_env()
    print(f"已连接：{ls.whoami().get('email')}")

    proj = ensure_project(ls, PROJECT_TITLE, reset=args.reset)
    pid = proj["id"]
    upsert_env("LS_PROJECT_ID", str(pid))

    if not args.skip_upload:
        before = count_tasks(ls, pid)
        print(f"导入前任务数：{before}")
        if before >= len(files):
            print("  已经导过，跳过上传（要重导用 --reset）")
        else:
            ok = upload(ls, pid, files)
            print(f"上传成功 {ok}/{len(files)}")

    after = count_tasks(ls, pid)
    print(f"\n项目 id={pid}  任务数={after}")
    print(f"打开：{ls.host}/projects/{pid}/data")
    return 0 if after >= len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
