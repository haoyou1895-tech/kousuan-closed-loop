"""把人工修正后的主动学习批次，导出成新的数据集版本 dv3.0。

和 dv2.0 的区别只有一个，但很关键：
    dv2.0 的增量是**随机抽样**（抽完才发现一半是干净的）；
    dv3.0 的增量是**定向抽样**（专挑模型画错边界的图）。
所以 dv3.0 的对照对象不是「数据变多了」，而是
「同样的标注量，先修最烂的那批」。

为了保证与前几版可比，这里**完全沿用 dv2.0 的目录结构与清单列名**：
    images/ labels/ train.txt val.txt data.yaml manifest.csv version.json
唯一的增量列是 n_model（模型原来画了几个框）和 n_final（修正后几个）。

三元组锁死：
    数据 = 本脚本产出
    配置 = train_yolo.py 参数（只换 --data）
    代码 = git commit，写进 version.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ls_client import LSClient  # noqa: E402

CLASS_NAME = "formula_row"
COLS = ["file", "boxes", "sha256", "source", "split", "width", "height",
        "from_version", "n_model", "n_final"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "no-git"
    except Exception:
        return "no-git"


def ls_boxes(ann: dict) -> list[tuple[float, float, float, float]]:
    """Label Studio 百分比坐标 -> YOLO 归一化 (cx, cy, w, h)。"""
    out = []
    for r in ann.get("result") or []:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]
        x, y = v["x"] / 100, v["y"] / 100
        w, h = v["width"] / 100, v["height"] / 100
        out.append((round(x + w / 2, 6), round(y + h / 2, 6),
                    round(w, 6), round(h, 6)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="dv3.0")
    ap.add_argument("--project", type=int, default=5)
    ap.add_argument("--img-dir", default="data/active/images")
    ap.add_argument("--manifest-in", default="data/active/manifest.csv")
    ap.add_argument("--parent", default="dv2.0")
    args = ap.parse_args()

    dst = ROOT / "data/versions" / args.version
    src_ver = ROOT / "data/versions" / args.parent

    if not (src_ver / "manifest.csv").exists():
        print(f"[ERROR] 父版本不完整：{src_ver}")
        return 1
    if dst.exists():
        shutil.rmtree(dst)
    for sub in ("images", "labels"):
        (dst / sub).mkdir(parents=True)

    parent = list(csv.DictReader(open(src_ver / "manifest.csv", encoding="utf-8-sig")))
    print(f"父版本 {args.parent}：{len(parent)} 张")

    # 父版本原样搬过来（字节级复制，不重新编码，避免哈希漂移）
    rows = []
    for r in parent:
        f = r["file"]
        shutil.copy2(src_ver / "images" / f, dst / "images" / f)
        shutil.copy2(src_ver / "labels" / f.replace(".jpg", ".txt"),
                     dst / "labels" / f.replace(".jpg", ".txt"))
        rows.append({c: r.get(c, "") for c in COLS})

    # 叠加本轮增量
    #
    # ⚠️ 坑：`/api/tasks/?project=N` 列表接口**不返回 annotations 明细**
    #    （只有 total_annotations 计数，annotations 字段恒为空列表），
    #    用它会把 86 张全判成「未标」。必须走项目导出接口。
    ls = LSClient.from_env()
    raw = ls.request("GET", f"/api/projects/{args.project}/export?exportType=JSON",
                     raw=True, timeout=120)
    tasks = json.loads(raw.decode("utf-8"))
    meta = {r["file"]: r for r in
            csv.DictReader(open(ROOT / args.manifest_in, encoding="utf-8-sig"))}

    added, skipped = [], []
    for t in tasks:
        # image 字段是完整 URL，且文件名带 LS 生成的 uuid 前缀（uuid-au_001.jpg），
        # 直接 Path(...).stem 会得到 "uuid-au_001"，导致后面找不到原图。
        raw_name = t["data"]["image"].split("/")[-1]
        stem = Path(raw_name.split("-", 1)[-1]).stem
        anns = [a for a in (t.get("annotations") or []) if not a.get("was_cancelled")]
        if not anns:
            skipped.append((stem, "未标"))
            continue
        boxes = ls_boxes(anns[-1])
        if not boxes:
            skipped.append((stem, "空标注"))
            continue
        src_img = ROOT / args.img_dir / f"{stem}.jpg"
        if not src_img.exists():
            skipped.append((stem, "找不到图"))
            continue

        fname = f"{stem}.jpg"
        shutil.copy2(src_img, dst / "images" / fname)
        with open(dst / "labels" / f"{stem}.txt", "w", encoding="utf-8") as f:
            for cx, cy, w, h in boxes:
                f.write(f"0 {cx} {cy} {w} {h}\n")

        from PIL import Image
        with Image.open(src_img) as im:
            W, H = im.size
        m = meta.get(fname, {})
        rows.append(dict(file=fname, boxes=len(boxes), sha256=sha256(src_img),
                         source="active_learned", split="train",
                         width=W, height=H, from_version=args.version,
                         n_model=m.get("n_pred", ""), n_final=len(boxes)))
        added.append(dict(file=fname, n_model=m.get("n_pred", ""), n_final=len(boxes)))

    if not added:
        print("[ERROR] 一张有效标注都没有，检查项目号和登录状态")
        return 1

    with open(dst / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    # 划分：沿用父版本的 split，新增图一律进 train
    train = [r["file"] for r in rows if r["split"] == "train"]
    val = [r["file"] for r in rows if r["split"] == "val"]
    for name, items in (("train.txt", train), ("val.txt", val)):
        with open(dst / name, "w", encoding="utf-8") as f:
            for it in items:
                f.write(f"{(dst / 'images' / it).as_posix()}\n")

    data_yaml = (f"path: {dst.as_posix()}\n"
                 f"train: train.txt\nval: val.txt\n"
                 f"names:\n  0: {CLASS_NAME}\n")
    (dst / "data.yaml").write_text(data_yaml, encoding="utf-8")

    tot_boxes = sum(int(r["boxes"]) for r in rows)

    # ---------- 选样判据的事后体检 ----------
    # 主动学习最容易犯的错：凭直觉设一个判据就上线，从没验证过它准不准。
    # 这里有标准答案 —— 人工实际删掉了哪些框。所以回头算三个判据的
    # 精确率（标出来的真有多少是错的）和召回率（真错的抓到多少），
    # 结果由 src/audit_r3_selection.py 预先算好，本脚本只负责写进版本档案。
    sel_audit = {}
    audit_path = ROOT / "reports/r3_selection_audit.json"
    if audit_path.exists():
        sel_audit = json.loads(audit_path.read_text(encoding="utf-8"))

    version = {
        "version": args.version,
        "parent": args.parent,
        "class": CLASS_NAME,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit(),
        "totals": {"images": len(rows), "boxes": tot_boxes,
                   "train": len(train), "val": len(val)},
        "increment": {
            "source": "active_learning",
            "project": args.project,
            "images": len(added),
            "note": ("用线上模型 m2_v2_s43 扫 379 张未用池，按「框贴页边」的可疑度挑 86 张，"
                     "人工逐框修正后回流。事后体检：该位置判据精确率仅 39.2%，"
                     "而「置信度<0.65」判据在同一份人工结果上精确率 86.8%、"
                     "检查成本从 2.42 框/真错降到 1.05 框/真错。"
                     "即选样方向对、判据过粗，详见 reports/r3_判据体检.md"),
            "n_model_total": sum(int(a["n_model"] or 0) for a in added),
            "n_final_total": sum(a["n_final"] for a in added),
        },
        "skipped": skipped,
        "selection_audit": sel_audit,
    }
    (dst / "version.json").write_text(json.dumps(version, ensure_ascii=False, indent=2),
                                      encoding="utf-8")

    model_tot = version["increment"]["n_model_total"]
    final_tot = version["increment"]["n_final_total"]
    print(f"\n{args.version} 生成完成")
    print(f"  父版本    {args.parent}（{len(parent)} 张）")
    print(f"  本轮增量  {len(added)} 张：模型原有 {model_tot} 框 -> 修正后 {final_tot} 框"
          f"（删掉 {model_tot - final_tot} 个）")
    print(f"  跳过      {len(skipped)} 张 {skipped[:5]}")
    print(f"  合计      {len(rows)} 张 / {tot_boxes} 框（train {len(train)} / val {len(val)}）")
    print(f"  git       {version['git_commit']}")
    print(f"  目录      {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
