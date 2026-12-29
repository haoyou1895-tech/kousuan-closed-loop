#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_env.py —— 环境自检
============================
在写任何业务代码之前先跑这个。它会告诉你：缺什么、怎么补、能不能开工。

设计原则：不 try-import 一堆然后崩掉，而是一次性把所有问题列清楚。
"""
from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PASS, FAIL, WARN = "✅", "❌", "⚠️ "

results = []


def record(level: str, name: str, detail: str, fix: str = "") -> None:
    results.append((level, name, detail, fix))


# --------------------------------------------------------------------------- #
# 1. Python
# --------------------------------------------------------------------------- #
def check_python() -> None:
    v = sys.version_info
    detail = f"{platform.python_version()} ({platform.system()} {platform.machine()})"
    if v.major == 3 and 10 <= v.minor <= 12:
        record(PASS, "Python", detail)
    elif v.major == 3 and v.minor >= 10:
        record(WARN, "Python", detail + "（3.13 部分库轮子可能缺失，建议 3.10/3.11）")
    else:
        record(FAIL, "Python", detail, "需要 3.10 及以上")


# --------------------------------------------------------------------------- #
# 2. 关键依赖
# --------------------------------------------------------------------------- #
REQUIRED = [
    ("torch", "torch", "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"),
    ("torchvision", "torchvision", "同上"),
    ("ultralytics", "ultralytics", "pip install ultralytics"),
    ("cv2", "opencv-python", "pip install opencv-python"),
    ("yaml", "pyyaml", "pip install pyyaml"),
    ("numpy", "numpy", "pip install numpy"),
    ("matplotlib", "matplotlib", "pip install matplotlib"),
    ("requests", "requests", "pip install requests"),
]

OPTIONAL = [
    ("paddle", "paddlepaddle", "仅用于预标注与零样本推理；训练走 PyTorch CRNN"),
    ("paddleocr", "paddleocr", "仅用于零样本识别基线"),
    ("onnxruntime", "onnxruntime", "量化与 ONNX 时延测试（D14 才需要）"),
    ("label_studio", "label-studio", "标注平台（D2 需要）"),
]


def check_imports() -> None:
    for mod, pkg, fix in REQUIRED:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            record(PASS, pkg, f"v{ver}")
        except Exception as e:                                   # noqa: BLE001
            record(FAIL, pkg, f"导入失败：{type(e).__name__}", fix)

    for mod, pkg, note in OPTIONAL:
        try:
            m = importlib.import_module(mod)
            record(PASS, pkg, f"v{getattr(m, '__version__', '?')}（{note}）")
        except Exception:                                        # noqa: BLE001
            record(WARN, pkg, f"未安装（{note}）", f"pip install {pkg.split('（')[0]}")


# --------------------------------------------------------------------------- #
# 3. GPU
# --------------------------------------------------------------------------- #
def check_gpu() -> None:
    try:
        import torch
    except Exception:                                            # noqa: BLE001
        record(FAIL, "CUDA", "torch 未装，无法判断", "先装 torch")
        return
    if not torch.cuda.is_available():
        record(WARN, "CUDA", "不可用，将回退 CPU（训练会慢 10 倍以上）",
               "确认驱动正常，或装 cu128 版本 torch")
        return
    name = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    record(PASS, "CUDA", f"{name} / {mem:.1f}GB / torch {torch.__version__}")
    if mem < 6:
        record(WARN, "显存", f"{mem:.1f}GB 偏小", "YOLO batch 降到 4，imgsz 降到 512")


# --------------------------------------------------------------------------- #
# 4. 命令行工具
# --------------------------------------------------------------------------- #
def check_cli() -> None:
    for cmd, note in [("git", "版本管理，三元组复现依赖它"),
                      ("label-studio", "标注平台，D2 需要")]:
        path = shutil.which(cmd)
        if path:
            record(PASS, cmd, path)
        else:
            fix = "pip install label-studio" if cmd == "label-studio" else "安装 Git"
            record(FAIL if cmd == "git" else WARN, cmd, f"未找到（{note}）", fix)


# --------------------------------------------------------------------------- #
# 5. 目录与配置
# --------------------------------------------------------------------------- #
def check_project() -> None:
    root = Path(__file__).resolve().parent.parent
    need = ["configs", "src", "data", "data/raw", "data/pool",
            "data/test_locked", "data/versions", "data/export",
            "models", "reports/figures", "docs"]
    missing = [d for d in need if not (root / d).exists()]
    if missing:
        record(FAIL, "目录结构", "缺失：" + ", ".join(missing),
               "按 README 的目录表补齐")
    else:
        record(PASS, "目录结构", "完整")

    cfg_path = root / "configs" / "task.yaml"
    if not cfg_path.exists():
        record(FAIL, "task.yaml", "不存在", "从模板恢复")
        return
    try:
        from common import CFG
        scene = CFG["project"]["primary_scene"]
        labels = CFG["labels"][scene]
        names = "/".join(x["zh"] for x in labels)
        record(PASS, "task.yaml", f"主场景={scene}，类别={len(labels)} 类（{names}）")
    except Exception as e:                                       # noqa: BLE001
        record(FAIL, "task.yaml", f"解析失败：{e}", "检查 YAML 缩进与 labels 结构")

    # git 仓库
    if (root / ".git").exists():
        try:
            branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                    cwd=root, capture_output=True, text=True,
                                    timeout=5).stdout.strip()
            record(PASS, "git 仓库", f"分支 {branch or '(尚无提交)'}")
        except Exception:                                        # noqa: BLE001
            record(WARN, "git 仓库", "已初始化但状态未知")
    else:
        record(FAIL, "git 仓库", "未初始化", "git init")


# --------------------------------------------------------------------------- #
# 6. 数据就绪度（D1 跑的时候这里应该全是 0，正常）
# --------------------------------------------------------------------------- #
def check_data() -> None:
    from common import list_images, rel, CFG
    raw_root = rel("data/raw/images")
    raw_n = len(list(raw_root.rglob("*.jpg"))) + len(list(raw_root.rglob("*.png"))) \
        if raw_root.exists() else 0
    pool = list_images(rel("data/pool"))
    locked = list_images(rel(CFG["split"]["locked_test_dir"]))
    record(PASS if raw_n else FAIL, "原始资产", f"{raw_n} 张（experiment3 导入）",
           "运行 src/import_exp3.py")
    record(PASS if pool else WARN, "候选池", f"{len(pool)} 张", "D3 后需 ≥100 张")
    record(PASS if locked else WARN, "锁定测试集", f"{len(locked)} 张",
           "D4 需封存 58 张 + 指纹清单")
    if locked and not (rel(CFG["split"]["locked_test_dir"]) / "hash_manifest.json").exists():
        record(FAIL, "测试集指纹", "有图但没有 hash_manifest.json",
               "运行 src/lock_test.py 封存")


# --------------------------------------------------------------------------- #
def main() -> int:
    check_python()
    check_imports()
    check_gpu()
    check_cli()
    check_project()
    check_data()

    print("\n" + "=" * 68)
    print(" 环境自检报告")
    print("=" * 68)
    for level, name, detail, fix in results:
        print(f"{level} {name:<16} {detail}")
        if fix and level != PASS:
            print(f"                  → {fix}")

    n_fail = sum(1 for r in results if r[0] == FAIL)
    print("-" * 68)
    if n_fail == 0:
        print(" 结论：可以开工。")
    else:
        print(f" 结论：{n_fail} 项阻塞，按上面的 → 修完再继续。")
    print("=" * 68 + "\n")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
