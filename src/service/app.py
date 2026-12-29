#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py —— 在线服务（第⑤环节「上线」这一半）
============================================
一个最小可用的文档识别服务：上传照片 → 返回框 → 用户纠错 → 触发回流。

为什么用单文件 FastAPI 而不是拆微服务
    这份作业要证明的是「闭环能不能转起来」，不是「系统架构成不成熟」。
    拆成三个服务只会让答辩时多三个进程要启动、多三个地方会挂。
    一个进程、一条数据流、一份日志，最容易讲清也最不容易出错。

接口
    POST /api/predict   上传图片，返回模型框
    POST /api/feedback  提交修正，触发回流判定
    GET  /api/stats     服务侧指标（请求量、修正率、回流率、时延分位）
    GET  /api/reflow    回流队列现状
    GET  /              前端页面

启动
    py src/service/app.py --weights models/m2_v2_s43/run/weights/best.pt --port 8077

为什么默认 conf=0.35
    服务端和预标注端共用同一套权衡：宁可多画（用户删一下），
    不要漏画（用户根本不知道该补什么）。这是产品判断，不是调参结果。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "service"))

from fastapi import FastAPI, File, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import reflow  # noqa: E402

SERVICE_DIR = ROOT / "data" / "service"
UPLOADS = SERVICE_DIR / "uploads"
REQ_LOG = SERVICE_DIR / "requests.jsonl"
FB_LOG = SERVICE_DIR / "feedback.jsonl"
DEPLOY_LOG = SERVICE_DIR / "deploys.jsonl"
STATIC = Path(__file__).resolve().parent / "static"
LEDGER = ROOT / "data" / "ledger.csv"

STATE = {"model": None, "tag": "", "prev": None, "conf": 0.35, "imgsz": 1280,
         "swapped_at": None, "cache": {}}

app = FastAPI(title="文档识别在线服务", version="1.1")


def _ledger_index() -> dict:
    """把台账读成 {模型名: 该行指标}。

    切换接口要用它做准入提示：模型能不能上线，不是由调用方说了算，
    而是由它在锁定测试集上的实测指标说了算。
    """
    if not LEDGER.exists():
        return {}
    out = {}
    with open(LEDGER, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = (row.get("model_version") or "").strip()
            if name:
                out[name] = row
    return out


def _scan_models() -> list[dict]:
    """扫描 models/ 下所有具备 best.pt 的版本，附带台账指标与准入判定。"""
    led = _ledger_index()
    out = []
    for d in sorted((ROOT / "models").iterdir()):
        w = d / "run" / "weights" / "best.pt"
        if not w.exists():
            continue
        row = led.get(d.name, {})
        try:
            m50 = float(row.get("mAP50") or 0)
            rec = float(row.get("recall") or 0)
        except ValueError:
            m50 = rec = 0.0
        eligible = m50 >= 0.95 and rec >= 0.98
        out.append({
            "tag": d.name,
            "path": str(w.relative_to(ROOT)).replace("\\", "/"),
            "size_mb": round(w.stat().st_size / 1024 / 1024, 2),
            "mAP50": m50, "recall": rec,
            "latency_p95_ms": row.get("latency_p95_ms", ""),
            "data_version": row.get("data_version", ""),
            "round": row.get("round", ""),
            "eligible": eligible,
            "active": d.name == STATE["tag"],
        })
    return out


def _load_model(tag: str):
    """按版本名加载权重。同一进程内缓存，切换来回不重复加载。"""
    if tag in STATE["cache"]:
        return STATE["cache"][tag]
    w = ROOT / "models" / tag / "run" / "weights" / "best.pt"
    if not w.exists():
        raise FileNotFoundError(tag)
    from ultralytics import YOLO

    m = YOLO(str(w))
    STATE["cache"][tag] = m
    return m


def _swap_to(tag: str, reason: str) -> dict:
    """把线上模型切到 tag，并记一条部署日志。

    切换只改内存指针，不动磁盘上的任何模型文件；
    因此回滚是切换的逆操作，不需要重新部署或重启进程。
    """
    if tag == STATE["tag"]:
        return {"ok": False, "msg": f"{tag} 已经是当前线上版本", "tag": tag}
    model = _load_model(tag)  # 先加载，失败则不切
    prev = STATE["tag"]
    STATE["prev"] = prev
    STATE["model"] = model
    STATE["tag"] = tag
    STATE["swapped_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _append(DEPLOY_LOG, {"ts": STATE["swapped_at"], "from": prev, "to": tag, "reason": reason})
    return {"ok": True, "from": prev, "to": tag, "reason": reason,
            "swapped_at": STATE["swapped_at"]}


class SwapReq(BaseModel):
    tag: str
    force: bool = False



class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Feedback(BaseModel):
    request_id: str
    boxes: list[Box]
    verdict: str = "edited"      # edited / correct


def _append(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    rid = uuid.uuid4().hex[:12]
    ext = Path(file.filename or "x.jpg").suffix.lower() or ".jpg"
    UPLOADS.mkdir(parents=True, exist_ok=True)
    dst = UPLOADS / f"{rid}{ext}"
    dst.write_bytes(await file.read())

    t0 = time.perf_counter()
    res = STATE["model"](str(dst), conf=STATE["conf"], imgsz=STATE["imgsz"],
                         verbose=False)[0]
    latency = (time.perf_counter() - t0) * 1000

    boxes = []
    for xyxy in res.boxes.xyxyn.tolist():
        boxes.append({"x1": round(xyxy[0], 6), "y1": round(xyxy[1], 6),
                      "x2": round(xyxy[2], 6), "y2": round(xyxy[3], 6)})
    scores = [round(float(s), 4) for s in res.boxes.conf.tolist()]

    h, w = res.orig_shape
    _append(REQ_LOG, {
        "request_id": rid, "file": dst.name, "orig_name": file.filename,
        "width": w, "height": h, "n_boxes": len(boxes),
        "boxes": boxes, "scores": scores,
        "latency_ms": round(latency, 1),
        "model_tag": STATE["tag"], "conf": STATE["conf"],
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return {"request_id": rid, "image_url": f"/media/{dst.name}",
            "width": w, "height": h, "boxes": boxes, "scores": scores,
            "latency_ms": round(latency, 1), "model_tag": STATE["tag"],
            "conf": STATE["conf"]}


@app.post("/api/feedback")
async def feedback(fb: Feedback):
    reqs = {r["request_id"]: r for r in _read_jsonl(REQ_LOG)}
    req = reqs.get(fb.request_id)
    if not req:
        return JSONResponse({"error": "未知的 request_id"}, status_code=404)

    pred = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in req["boxes"]]
    user = [(b.x1, b.y1, b.x2, b.y2) for b in fb.boxes]

    verdict = reflow.judge(pred, user)
    img_path = UPLOADS / req["file"]
    verdict = reflow.enqueue(verdict, img_path, user, fb.request_id,
                             req["model_tag"], req["conf"])

    _append(FB_LOG, {
        "request_id": fb.request_id, "user_verdict": fb.verdict,
        "n_model": verdict["n_model"], "n_user": verdict["n_user"],
        "n_missed": verdict["n_missed"], "n_extra": verdict["n_extra"],
        "n_drift": verdict["n_drift"], "kinds": verdict["kinds"],
        "action": verdict["action"], "reason": verdict["reason"],
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return verdict


@app.get("/api/stats")
async def stats():
    reqs = _read_jsonl(REQ_LOG)
    fbs = _read_jsonl(FB_LOG)
    lats = sorted(r["latency_ms"] for r in reqs) or [0.0]

    def pct(p: float) -> float:
        k = max(0, min(len(lats) - 1, int(round(p / 100 * (len(lats) - 1)))))
        return round(lats[k], 1)

    n_change = sum(1 for f in fbs if f["n_missed"] + f["n_extra"] > 0)
    enq = [f for f in fbs if f["action"] == "reflow_enqueued"]
    kinds: dict[str, int] = {}
    for f in fbs:
        for k in f["kinds"]:
            kinds[k] = kinds.get(k, 0) + 1

    return {
        "requests": len(reqs),
        "unique_images": len({r["file"] for r in reqs}),
        "feedback": len(fbs),
        "feedback_rate": round(len(fbs) / len(reqs), 4) if reqs else 0,
        "corrected": n_change,
        "correct_rate": round(n_change / len(fbs), 4) if fbs else 0,
        "reflow_enqueued": len(enq),
        "reflow_skipped": len(fbs) - len(enq),
        "error_kinds": kinds,
        "latency_p50_ms": pct(50),
        "latency_p95_ms": pct(95),
        "latency_max_ms": round(lats[-1], 1),
        "model_tag": STATE["tag"],
        "conf": STATE["conf"],
        "quota": reflow.class_counts(),
        "quota_cap": reflow.MAX_PER_CLASS,
    }


@app.get("/api/reflow")
async def reflow_queue():
    rows = reflow._read_manifest()  # noqa: SLF001  同包内直接用
    return {"count": len(rows), "items": rows[-50:]}


@app.get("/api/models")
async def models():
    """可用模型清单，带准入判定与部署历史。答辩时用它演示版本管理。"""
    deploys = _read_jsonl(DEPLOY_LOG)
    return {"active": STATE["tag"], "prev": STATE["prev"],
            "swapped_at": STATE["swapped_at"],
            "models": _scan_models(), "deploys": deploys[-20:]}


@app.post("/api/switch")
async def switch(req: SwapReq):
    """切到指定模型版本。

    默认拒绝切到未通过准入的版本（mAP@0.5 < 0.95 或召回 < 0.98），
    要强制切换必须显式传 force=true，且该次切换会连同 reason 一起进部署日志。
    这样做是为了让"上线"是一个有门槛的动作，而不是谁都能改一个变量。
    """
    cand = {m["tag"]: m for m in _scan_models()}
    if req.tag not in cand:
        return JSONResponse({"error": f"没有这个版本：{req.tag}"}, status_code=404)
    if not cand[req.tag]["eligible"] and not req.force:
        return JSONResponse({
            "error": "该版本未通过准入校验，如确需切换请传 force=true",
            "detail": {"mAP50": cand[req.tag]["mAP50"], "recall": cand[req.tag]["recall"],
                       "阈值": "mAP50≥0.95 且 recall≥0.98"},
        }, status_code=409)
    reason = "force" if (not cand[req.tag]["eligible"] and req.force) else "normal"
    return _swap_to(req.tag, reason)


@app.post("/api/rollback")
async def rollback():
    """回滚到上一个线上版本。没有上一个版本时明确报错，不做静默处理。"""
    if not STATE["prev"]:
        return JSONResponse({"error": "没有可回滚的历史版本"}, status_code=409)
    return _swap_to(STATE["prev"], "rollback")


@app.get("/media/{name}")
async def media(name: str):
    p = UPLOADS / name
    if not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/m2_v2_s43/run/weights/best.pt")
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1280)
    args = ap.parse_args()

    from ultralytics import YOLO
    import uvicorn

    wpath = ROOT / args.weights
    if not wpath.exists():
        print(f"[X] 权重不存在：{wpath}")
        return 1
    STATE["model"] = YOLO(str(wpath))
    STATE["tag"] = wpath.parents[2].name if len(wpath.parents) > 2 else wpath.stem
    STATE["conf"] = args.conf
    STATE["imgsz"] = args.imgsz

    SERVICE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"模型 {args.weights}  conf={args.conf}  imgsz={args.imgsz}")
    print(f"服务地址 http://localhost:{args.port}/")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
