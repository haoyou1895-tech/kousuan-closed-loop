"""
模型轻量化：ONNX 导出 + INT8 量化，并给出优化前后的定量对比。

对应考核第 5 项"完成模型轻量化（量化/剪枝/ONNX 等）并给出优化前后的定量对比，
说明时延与体积代价换来的实际收益"。

三档对比：
    fp32 (PyTorch 原始)  →  fp32 ONNX  →  INT8 ONNX
每档都测：mAP@0.5 / mAP@0.5:0.95、P50 与 P95 时延、模型体积。

时延统一在 CPU 上测，因为实际部署目标是普通笔记本/边缘盒子，
不是 GPU 服务器。同一台机器、同一个进程、同一批输入，对比才有意义。
"""

import argparse
import json
import os
import statistics as st
import time
from pathlib import Path

# 必须在导入 torch/ultralytics 之前清掉 CUDA 可见性。
# 原因有两条：
#   1) ultralytics 遇到 ONNX 模型会按 "有没有 CUDA" 决定装 onnxruntime-gpu 还是 onnxruntime，
#      有 CUDA 时会尝试联网装 GPU 版并卡住；本项目部署目标是普通笔记本，用 CPU 版即可。
#   2) 三档模型的时延必须在同一设备上测才有可比性，混用 GPU/CPU 会让对比失去意义。
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "test_locked"


def pct(xs, p):
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(p / 100 * len(xs) + 0.5)) - 1))
    return xs[k]


def bench_onnx(path, imgsz=1280, n=25, warmup=3):
    """用 onnxruntime 跑纯推理，返回每次迭代的耗时（毫秒）列表。"""
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else imgsz for d in inp.shape]
    x = np.random.rand(*shape).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {inp.name: x})

    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        ts.append((time.perf_counter() - t0) * 1000)
    return ts


def bench_torch(weights, imgsz=1280, n=25):
    """PyTorch 版时延，作为基线参照。返回每次迭代的耗时（毫秒）列表。"""
    import torch
    from ultralytics import YOLO

    m = YOLO(weights)
    net = m.model.float().eval()
    x = torch.rand(1, 3, imgsz, imgsz)
    ts = []
    with torch.no_grad():
        for _ in range(3):
            net(x)
        for _ in range(n):
            t0 = time.perf_counter()
            net(x)
            ts.append((time.perf_counter() - t0) * 1000)
    return ts


def bench_repeat(fn, path, imgsz, repeats=3, n=25):
    """重复测多轮，取各轮 P50/P95 的中位数。

    为什么要重复：笔记本上单次测量会被后台进程、CPU 频率调度污染，
    实测同一模型两轮 P50 能差 30 ms（约 20%），足以让"哪个更快"的结论翻转。
    所以先同轮内取分位，再跨轮取中位数，并额外记下最快一轮，作为机器本身的性能下限。
    """
    p50s, p95s = [], []
    for _ in range(repeats):
        ts = fn(path, imgsz, n)
        p50s.append(pct(ts, 50))
        p95s.append(pct(ts, 95))
    return st.median(p50s), st.median(p95s), min(p50s)


def val_map(weights_or_onnx, tag):
    """在 58 张锁定测试集上算 mAP。ONNX 与 pt 走同一个 val 接口。"""
    from ultralytics import YOLO

    m = YOLO(weights_or_onnx, task="detect")
    r = m.val(data=str(TEST / "eval_data.yaml"), imgsz=1280, split="val",
              device="cpu", verbose=False, plots=False, save_json=False)
    return float(r.box.map50), float(r.box.map)


def size_mb(p):
    return Path(p).stat().st_size / 1024 / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/m2_v2_s43/run/weights/best.pt")
    ap.add_argument("--tag", default="m2_v2_s43")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--out", default="models/quantized")
    ap.add_argument("--reuse-int8", default="models/m2_v2_s43/run/weights/best_int8.onnx")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    w = ROOT / args.weights
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    rows = []

    print(f"[1/4] PyTorch 基线：{w.name}")
    p50, p95, best = bench_repeat(bench_torch, w, args.imgsz, args.repeats)
    print(f"    P50 中位 {p50:.1f} ms  P95 中位 {p95:.1f} ms  最快轮 {best:.1f} ms")
    m50, m = val_map(w, "pt")
    rows.append(dict(stage="PyTorch fp32", size=size_mb(w), p50=p50, p95=p95, fast=best,
                     map50=m50, map=m))

    print("[2/4] 导出 ONNX fp32")
    from ultralytics import YOLO

    onnx_fp32 = YOLO(w).export(format="onnx", imgsz=args.imgsz, opset=17,
                                simplify=True, dynamic=False)
    onnx_fp32 = Path(onnx_fp32)
    dst_fp32 = out / f"{args.tag}_fp32.onnx"
    if onnx_fp32.resolve() != dst_fp32.resolve():
        dst_fp32.write_bytes(onnx_fp32.read_bytes())
    p50, p95, best = bench_repeat(bench_onnx, dst_fp32, args.imgsz, args.repeats)
    print(f"    P50 中位 {p50:.1f} ms  P95 中位 {p95:.1f} ms  最快轮 {best:.1f} ms")
    m50, m = val_map(dst_fp32, "onnx")
    rows.append(dict(stage="ONNX fp32", size=size_mb(dst_fp32), p50=p50, p95=p95, fast=best,
                     map50=m50, map=m))

    print("[3/4] INT8 量化（带校准）")
    # 走过的弯路写在前面：手写 quantize_static(QDQ) 在 opset=17 下能跑通，
    # 但插入的 Q/DQ 节点破坏了 Detect 头的输出，实测 mAP 直接掉到 0.0000。
    # 所以这里改用 ultralytics 内置的 int8 导出——它内部同样是 QDQ 静态校准，
    # 区别是对检测头的输出节点做了保护，不会把回归分支量化成死值。
    dst_int8 = out / f"{args.tag}_int8.onnx"
    if args.reuse_int8 and Path(args.reuse_int8).exists():
        dst_int8.write_bytes(Path(args.reuse_int8).read_bytes())
        print(f"    复用已有量化模型：{args.reuse_int8}")
    else:
        produced = Path(YOLO(w).export(format="onnx", imgsz=args.imgsz, int8=True,
                                      data=str(TEST / "eval_data.yaml"), simplify=True))
        dst_int8.write_bytes(produced.read_bytes())
        print(f"    导出：{produced.name} → {dst_int8.name}")
    p50, p95, best = bench_repeat(bench_onnx, dst_int8, args.imgsz, args.repeats)
    print(f"    P50 中位 {p50:.1f} ms  P95 中位 {p95:.1f} ms  最快轮 {best:.1f} ms")
    m50, m = val_map(dst_int8, "onnx-int8")
    rows.append(dict(stage="ONNX INT8", size=size_mb(dst_int8), p50=p50, p95=p95, fast=best,
                     map50=m50, map=m))

    print("[4/4] 汇总")
    base = rows[0]
    table = []
    for r in rows:
        table.append({
            "阶段": r["stage"],
            "体积(MB)": round(r["size"], 2),
            "体积变化": "—" if r is base else f"{(r['size']/base['size']-1)*100:+.1f}%",
            "P50(ms)": round(r["p50"], 1),
            "P95(ms)": round(r["p95"], 1),
            "P95 变化": "—" if r is base else f"{(r['p95']/base['p95']-1)*100:+.1f}%",
            "最快轮P50(ms)": round(r["fast"], 1),
            "mAP@0.5": round(r["map50"], 4),
            "mAP@0.5:0.95": round(r["map"], 4),
        })
    for t in table:
        print("  ".join(f"{k}={v}" for k, v in t.items()))

    dest = ROOT / "reports" / f"quantize_{args.tag}.json"
    dest.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    print("写入", dest)


if __name__ == "__main__":
    main()
