#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
timing_api.py —— 通过 Label Studio 公开只读 API 复算「纯手工 / 预标注」计时
==========================================================================
背景（docs/第一阶段全面审计.md 第二项 P1）：
    原脚本 src/timing_from_ls.py 直接读 ls_data/label_studio.sqlite3，
    与「标注平台只允许通过公开 API 交互」的约束冲突。

本脚本只做只读采集与统计：
    1. 复用 LSClient（唯一认证与请求入口），只发 GET 请求；
    2. 分页读取指定项目下的任务列表，再逐个读取任务详情拿 annotations；
    3. 每条 annotation 记一条原始事件：任务号、标注 ID、lead_time、
       created_at / updated_at、was_cancelled；
    4. 原始事件、任务清单、汇总三者分文件保存；
    5. 不读 SQLite、不打印密钥、不输出任务文本或标注结果（result 不落盘）；
    6. 分组只由「任务所属项目号」决定，绝不按文件名猜测是 A 还是 B；
       文件名只作为追溯字段原样记录，不参与任何统计或判定。

口径（全部写进 summary.json 的 rules）：
    - active   = was_cancelled 为 false 的提交；cancelled 单独计数，不进统计；
    - duration_status: ok (lead_time > 0) / missing (null 或无法解析) /
      non_positive (<= 0)；
    - 事件级中位数：所有 active 且 ok 的 annotation 的 lead_time 中位数；
    - 任务级中位数：同一任务有多次 active 提交时，取 created_at（次选标注 ID）
      最大的那次作为该任务口径，再对每个任务取中位数；两种分母都写进汇总；
    - 多页返回同一任务 / 同一标注重复出现时去重并计数，不重复统计。

用法：
    python src/timing_api.py --self-test
        脱离服务，用明确标记为 MOCK 的模拟数据测试分页、缺值、重复与中位数，
        输出写到 reports/audit_timing/selftest/（文件名以 mock_ 开头）。

    python src/timing_api.py --project-a 2 --project-b 3
        只读访问本机 Label Studio，输出写到 reports/audit_timing/。
        服务不可达时以返回码 2 退出，不写任何结果文件。
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 与 ls_client 同目录，直接运行时 src/ 在 sys.path 上
from ls_client import LSClient

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "reports" / "audit_timing"
SELFTEST_SUBDIR = "selftest"

EVENT_FIELDS = [
    "data_origin", "project_id", "group", "task_id", "annotation_id",
    "annotation_state", "duration_status", "lead_time_raw", "lead_time_s",
    "created_at", "updated_at", "image_name",
]

TASK_FIELDS = [
    "data_origin", "project_id", "group", "task_id", "annotation_count",
    "active_count", "cancelled_count", "active_ok_count", "active_missing_count",
    "active_non_positive_count", "multiple_active", "latest_active_annotation_id",
    "latest_active_lead_s", "latest_active_duration_status", "prediction_count_at_query",
    "image_name",
]

SUMMARY_CSV_FIELDS = [
    "group", "project_id", "tasks_unique", "tasks_with_annotations",
    "tasks_without_annotations", "tasks_multiple_active", "annotations_total",
    "annotations_active", "annotations_cancelled", "active_duration_ok",
    "active_duration_missing", "active_duration_non_positive", "tasks_valid_latest",
    "median_annotation_lead_s", "median_task_latest_lead_s",
]


# ---------------------------------------------------------------------------
# 字段解析（只取元数据，不碰 result / data 文本）
# ---------------------------------------------------------------------------
def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _as_float_or_none(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _duration_status(raw: Any) -> tuple[str, float | None]:
    """返回 (状态, 数值)。状态：ok / missing / non_positive。"""
    val = _as_float_or_none(raw)
    if val is None:
        return "missing", None
    if val <= 0:
        return "non_positive", val
    return "ok", val


def _fmt_lead(v: float | None) -> str:
    if v is None:
        return ""
    return f"{v:.6f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))


def _median_str(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(st.median(values)), 4)


def _image_name(task: dict) -> str:
    """仅作追溯：从任务 data.image 取最后一段文件名；绝不用于分组或判定。"""
    try:
        url = str((task.get("data") or {}).get("image") or "")
        name = url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        return name
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------
# 公开只读 API 采集
# ---------------------------------------------------------------------------
def fetch_project_tasks(client: Any, project_id: int, page_size: int = 100,
                        max_pages: int = 1000) -> tuple[list[dict], dict]:
    """
    分页读取 /api/tasks/?project={pid}&page=N&page_size=M。

    兼容两种返回结构：
      - dict：{"tasks": [...], "total": 整数?}（或 DRF 的 results/count）
      - list：[...]（1.23 部分配置下不带 count）
    返回 (去重后的任务列表, 分页审计信息)。
    """
    seen: dict[int, dict] = {}
    duplicate_task_rows = 0
    pages_fetched = 0
    total_reported: int | None = None
    stopped_by = ""

    for page in range(1, max_pages + 1):
        path = (f"/api/tasks/?project={project_id}"
                f"&page={page}&page_size={page_size}")
        resp = client.request("GET", path)
        pages_fetched += 1

        items: list
        total: Any = None
        if isinstance(resp, dict):
            items = resp.get("tasks")
            if items is None:
                items = resp.get("results") or []
            total = resp.get("total", resp.get("count"))
        elif isinstance(resp, list):
            items = resp
        else:
            items = []
        if total is not None:
            try:
                total_reported = int(total)
            except (TypeError, ValueError):
                pass

        if not items:
            stopped_by = "empty_page"
            break

        new_rows = 0
        for t in items:
            if not isinstance(t, dict) or t.get("id") is None:
                continue
            tid = t["id"]
            if tid in seen:
                duplicate_task_rows += 1
                continue
            seen[tid] = t
            new_rows += 1

        # 停止条件：有 total 看页码覆盖；无 total 看本页是否满页。
        if total_reported is not None and page * page_size >= total_reported:
            stopped_by = "total_reached"
            break
        if total_reported is None and len(items) < page_size:
            stopped_by = "short_page"
            break
        if new_rows == 0:
            # 服务端忽略 page 参数时避免死循环
            stopped_by = "no_new_rows_guard"
            break
    else:
        raise RuntimeError(f"项目 {project_id} 分页超过 max_pages={max_pages}")

    info = {
        "pages_fetched": pages_fetched,
        "tasks_unique": len(seen),
        "duplicate_task_rows_skipped": duplicate_task_rows,
        "total_field_reported": total_reported,
        "stopped_by": stopped_by,
    }
    return list(seen.values()), info


def collect_project(client: Any, project_id: int, group: str,
                    page_size: int, data_origin: str) -> dict:
    """读取一个项目的任务、详情、事件，返回结构化结果（不写盘）。"""
    tasks, pinfo = fetch_project_tasks(client, project_id, page_size)
    events: list[dict] = []
    task_rows: list[dict] = []
    dup_ann = 0
    detail_requests = 0
    warnings: list[str] = []

    # 任务按 id 排序，保证输出确定性
    for t in sorted(tasks, key=lambda x: x["id"]):
        tid = t["id"]
        detail = client.request("GET", f"/api/tasks/{tid}/")
        detail_requests += 1
        if not isinstance(detail, dict):
            detail = {}
        anns = detail.get("annotations")
        if anns is None:
            anns = (t.get("annotations") or [])
        # 详情里的 data/predictions 等文本一律不输出，只记预测条数
        image_name = _image_name(detail if detail.get("data") else t)
        pred_count = len(detail.get("predictions") or [])

        seen_ann: set = set()
        ann_rows: list[dict] = []
        for idx, a in enumerate(anns):
            if not isinstance(a, dict):
                continue
            aid = a.get("id")
            if aid is None:
                # 极少数坏数据缺 id：不丢弃但用占位并告警
                aid_key = f"__noid__{tid}_{idx}"
                warnings.append(f"task {tid} 第 {idx} 条标注缺 id，使用占位")
            else:
                aid_key = aid
            if aid_key in seen_ann:
                dup_ann += 1
                continue
            seen_ann.add(aid_key)

            cancelled = bool(a.get("was_cancelled"))
            raw_lead = a.get("lead_time")
            d_status, lead_val = _duration_status(raw_lead)
            ann_row = {
                "data_origin": data_origin,
                "project_id": project_id,
                "group": group,
                "task_id": tid,
                "annotation_id": aid if aid is not None else "",
                "annotation_state": "cancelled" if cancelled else "active",
                "duration_status": d_status,
                "lead_time_raw": "" if raw_lead is None else str(raw_lead),
                "lead_time_s": _fmt_lead(lead_val) if d_status != "missing" else "",
                "created_at": str(a.get("created_at") or ""),
                "updated_at": str(a.get("updated_at") or ""),
                "image_name": image_name,
            }
            events.append(ann_row)
            ann_rows.append({**ann_row, "_cancelled": cancelled,
                             "_lead_val": lead_val})

        active = [r for r in ann_rows if not r["_cancelled"]]
        cancelled_rows = [r for r in ann_rows if r["_cancelled"]]
        # 任务级「最新一次 active 提交」：created_at 最大，其次 annotation_id
        latest = None
        if active:
            latest = max(active, key=lambda r: (r["created_at"], str(r["annotation_id"])))
        task_rows.append({
            "data_origin": data_origin,
            "project_id": project_id,
            "group": group,
            "task_id": tid,
            "annotation_count": len(ann_rows),
            "active_count": len(active),
            "cancelled_count": len(cancelled_rows),
            "active_ok_count": sum(1 for r in active if r["duration_status"] == "ok"),
            "active_missing_count": sum(1 for r in active if r["duration_status"] == "missing"),
            "active_non_positive_count": sum(1 for r in active if r["duration_status"] == "non_positive"),
            "multiple_active": int(len(active) > 1),
            "latest_active_annotation_id": latest["annotation_id"] if latest else "",
            "latest_active_lead_s": latest["lead_time_s"] if latest else "",
            "latest_active_duration_status": latest["duration_status"] if latest else "no_active",
            "prediction_count_at_query": pred_count,
            "image_name": image_name,
            "_latest": latest,
        })

    return {
        "project_id": project_id,
        "group": group,
        "tasks": task_rows,
        "events": events,
        "pagination": pinfo,
        "detail_requests": detail_requests,
        "duplicate_annotation_ids_skipped": dup_ann,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 统计与输出
# ---------------------------------------------------------------------------
def summarize_group(collected: dict) -> dict:
    tasks = collected["tasks"]
    events = collected["events"]
    active_events = [e for e in events if e["annotation_state"] == "active"]
    cancelled_events = [e for e in events if e["annotation_state"] == "cancelled"]

    def cnt(rows: list[dict], status: str) -> int:
        return sum(1 for r in rows if r["duration_status"] == status)

    valid_event_vals: list[float] = []
    for e in active_events:
        if e["duration_status"] == "ok":
            valid_event_vals.append(float(e["lead_time_s"]))

    # 任务级：每任务取最新 active 提交，只有 ok 的进中位数
    latest_vals: list[float] = []
    tasks_multi = 0
    for t in tasks:
        if t["multiple_active"]:
            tasks_multi += 1
        la = t.get("_latest")
        if la and la["duration_status"] == "ok":
            latest_vals.append(float(la["lead_time_s"]))

    return {
        "group": collected["group"],
        "project_id": collected["project_id"],
        "tasks_unique": len(tasks),
        "tasks_with_annotations": sum(1 for t in tasks if t["annotation_count"] > 0),
        "tasks_without_annotations": sum(1 for t in tasks if t["annotation_count"] == 0),
        "tasks_multiple_active": tasks_multi,
        "annotations_total": len(events),
        "annotations_active": len(active_events),
        "annotations_cancelled": len(cancelled_events),
        "active_duration_ok": cnt(active_events, "ok"),
        "active_duration_missing": cnt(active_events, "missing"),
        "active_duration_non_positive": cnt(active_events, "non_positive"),
        "cancelled_duration_ok": cnt(cancelled_events, "ok"),
        "cancelled_duration_missing": cnt(cancelled_events, "missing"),
        "cancelled_duration_non_positive": cnt(cancelled_events, "non_positive"),
        "tasks_valid_latest": len(latest_vals),
        "median_annotation_lead_s": _median_str(valid_event_vals),
        "median_task_latest_lead_s": _median_str(latest_vals),
        "pagination": collected["pagination"],
        "detail_requests": collected["detail_requests"],
        "duplicate_annotation_ids_skipped": collected["duplicate_annotation_ids_skipped"],
        "warnings": collected["warnings"],
    }


def build_focus_evidence(collected_by_group: dict, focus_task_id: int) -> dict:
    """
    对指定任务（默认 34）只列公开只读 API 能核实的事实：
    属于哪些被查询项目、标注记录字段、查询时刻挂着的预测条数。
    不做任何「当时界面展示什么 / 实际操作是什么」的推断。
    """
    memberships = []
    for group, col in collected_by_group.items():
        for t in col["tasks"]:
            if t["task_id"] != focus_task_id:
                continue
            anns = [
                {
                    "annotation_id": e["annotation_id"],
                    "annotation_state": e["annotation_state"],
                    "lead_time_raw": e["lead_time_raw"],
                    "lead_time_s": e["lead_time_s"],
                    "duration_status": e["duration_status"],
                    "created_at": e["created_at"],
                    "updated_at": e["updated_at"],
                }
                for e in col["events"] if e["task_id"] == focus_task_id
            ]
            memberships.append({
                "project_id": col["project_id"],
                "group": group,
                "annotation_count": t["annotation_count"],
                "active_count": t["active_count"],
                "cancelled_count": t["cancelled_count"],
                "prediction_count_at_query": t["prediction_count_at_query"],
                "image_name": t["image_name"],
                "annotations": anns,
            })
    return {
        "focus_task_id": focus_task_id,
        "found_in_queried_projects": bool(memberships),
        "queried_project_ids": {g: c["project_id"] for g, c in collected_by_group.items()},
        "memberships": memberships,
        "evidence_limits": [
            "仅记录公开只读 API 在本次查询时刻返回的字段，不代表历史时刻界面状态。",
            "prediction_count_at_query 是查询时刻任务下挂着的预测条数，不能证明标注时是否展示过预标注。",
            "lead_time 为平台记录值，本脚本无法核实其对应的人工操作过程。",
            "项目归属只能证明任务当前位于哪个项目，不能单独解释历史文档/清单的冲突记载。",
            "未读取 SQLite、未读取任务文本与标注结果内容。",
        ],
    }


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def write_outputs(out_dir: Path, collected_by_group: dict, groups_summary: list[dict],
                  focus: dict, meta: dict, data_origin: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "mock_" if data_origin == "MOCK" else ""
    events_all: list[dict] = []
    tasks_all: list[dict] = []
    for col in collected_by_group.values():
        events_all.extend(col["events"])
        tasks_all.extend(col["tasks"])

    events_csv = out_dir / f"{suffix}timing_api_events_raw.csv"
    tasks_csv = out_dir / f"{suffix}timing_api_tasks_raw.csv"
    summary_json = out_dir / f"{suffix}timing_api_summary.json"
    summary_csv = out_dir / f"{suffix}timing_api_summary.csv"
    focus_json = out_dir / f"{suffix}task{focus['focus_task_id']}_evidence.json"

    write_csv(events_csv, EVENT_FIELDS, events_all)
    write_csv(tasks_csv, TASK_FIELDS, tasks_all)
    write_csv(summary_csv, SUMMARY_CSV_FIELDS, groups_summary)

    summary = {
        "schema": "timing_api_summary/v1",
        "data_origin": data_origin,  # "API_LIVE" 或 "MOCK"
        "mock_selftest": data_origin == "MOCK",
        "generated_at_utc": _now_utc(),
        "meta": meta,
        "source": {
            "type": "Label Studio public read-only API",
            "endpoints": [
                "GET /api/tasks/?project={pid}&page={n}&page_size={m}",
                "GET /api/tasks/{tid}/",
            ],
            "sqlite_accessed": False,
            "task_text_or_result_printed": False,
        },
        "rules": {
            "grouping": "仅按任务所属项目号分组；文件名只作追溯字段，不参与分组或判定。",
            "annotation_state": "was_cancelled=false 记为 active；true 记为 cancelled，单独计数不进耗时统计。",
            "duration_status": "ok: lead_time>0；missing: null/无法解析；non_positive: <=0。",
            "median_annotation_lead_s": "所有 active 且 duration_status=ok 的 annotation 的 lead_time 中位数；分母=active_duration_ok。",
            "median_task_latest_lead_s": "同一任务多次 active 提交时取 created_at 最大（并列取标注 ID 最大）的一次作为该任务值；只对最新状态为 ok 的任务求中位数；分母=tasks_valid_latest。",
            "duplicates": "跨页重复任务按 task_id 去重；同一任务内重复 annotation_id 去重；重复数单独计数。",
        },
        "groups": groups_summary,
        "integrity": {
            "duplicate_task_rows_skipped_total": sum(
                c["pagination"]["duplicate_task_rows_skipped"] for c in collected_by_group.values()),
            "duplicate_annotation_ids_skipped_total": sum(
                c["duplicate_annotation_ids_skipped"] for c in collected_by_group.values()),
            "pages_fetched_total": sum(c["pagination"]["pages_fetched"] for c in collected_by_group.values()),
            "detail_requests_total": sum(c["detail_requests"] for c in collected_by_group.values()),
            "raw_event_rows": len(events_all),
            "raw_task_rows": len(tasks_all),
        },
        "focus_task": focus,
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    focus_json.write_text(json.dumps(focus, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "events_csv": str(events_csv),
        "tasks_csv": str(tasks_csv),
        "summary_json": str(summary_json),
        "summary_csv": str(summary_csv),
        "focus_json": str(focus_json),
        "raw_event_rows": len(events_all),
    }


# ---------------------------------------------------------------------------
# 自测：完全脱离服务与 .env，数据全部是 MOCK
# ---------------------------------------------------------------------------
class MockLSClient:
    """只响应预置 GET 路径的假客户端；任何未预置或非 GET 调用立即失败。"""

    MOCK_TAG = "MOCK"

    def __init__(self, pages: dict[str, Any], details: dict[str, Any]):
        self.pages = pages
        self.details = details
        self.calls: list[str] = []

    def request(self, method: str, path: str, *args, **kwargs):
        if method != "GET":
            raise AssertionError(f"MOCK 客户端只允许 GET，收到 {method} {path}")
        self.calls.append(path)
        if path in self.pages:
            return json.loads(json.dumps(self.pages[path], ensure_ascii=False))
        if path in self.details:
            return json.loads(json.dumps(self.details[path], ensure_ascii=False))
        raise AssertionError(f"MOCK 未预置路径：{path}")


def _mock_fixture() -> tuple[MockLSClient, dict]:
    # 模拟项目号 902/903，任务号 9001+，避免与真实 2/3 项目或 34 号混淆
    def ann(aid, lead, created, cancelled=False, updated=None):
        return {
            "id": aid, "lead_time": lead, "was_cancelled": cancelled,
            "created_at": created, "updated_at": updated or created,
            "result": [{"value": {"text": "MOCK_RESULT_SHOULD_NOT_BE_WRITTEN"}}],
        }

    pages = {
        # A 组：4 个任务，page_size=2 → 2 页
        "/api/tasks/?project=902&page=1&page_size=2": {
            "tasks": [{"id": 9001}, {"id": 9002}], "total": 4},
        "/api/tasks/?project=902&page=2&page_size=2": {
            "tasks": [{"id": 9003}, {"id": 9004}], "total": 4},
        # B 组：total=4 但第 2 页重复返回 9006（测试跨页重复任务去重）
        "/api/tasks/?project=903&page=1&page_size=2": {
            "tasks": [{"id": 9005}, {"id": 9006}], "total": 4},
        "/api/tasks/?project=903&page=2&page_size=2": {
            "tasks": [{"id": 9006}, {"id": 9007}], "total": 4},
    }
    details = {
        "/api/tasks/9001/": {"id": 9001, "data": {"image": "/MOCK/9001.jpg"},
                             "annotations": [ann(91001, 10.0, "2026-01-01T10:00:00Z")],
                             "predictions": []},
        "/api/tasks/9002/": {"id": 9002, "data": {"image": "/MOCK/9002.jpg"},
                             "annotations": [
                                 ann(91002, None, "2026-01-01T09:00:00Z"),
                                 ann(91003, 0, "2026-01-01T09:05:00Z")],
                             "predictions": []},
        "/api/tasks/9003/": {"id": 9003, "data": {"image": "/MOCK/9003.jpg"},
                             "annotations": [ann(91004, 100.0, "2026-01-01T09:10:00Z", True)],
                             "predictions": []},
        "/api/tasks/9004/": {"id": 9004, "data": {"image": "/MOCK/9004.jpg"},
                             "annotations": [
                                 ann(91005, 20.0, "2026-01-01T10:00:00Z"),
                                 ann(91006, 40.0, "2026-01-01T11:00:00Z")],
                             "predictions": [{"id": 1}]},
        "/api/tasks/9005/": {"id": 9005, "data": {"image": "/MOCK/9005.jpg"},
                             "annotations": [
                                 ann(91007, 5.0, "2026-01-01T12:00:00Z"),
                                 ann(91008, 7.0, "2026-01-01T12:05:00Z")],
                             "predictions": []},
        "/api/tasks/9006/": {"id": 9006, "data": {"image": "/MOCK/9006.jpg"},
                             "annotations": [
                                 ann(91009, 1.0, "2026-01-01T12:10:00Z"),
                                 ann(91011, 50.0, "2026-01-01T12:11:00Z", True)],
                             "predictions": []},
        "/api/tasks/9007/": {"id": 9007, "data": {"image": "/MOCK/9007.jpg"},
                             "annotations": [
                                 ann(91010, 3.0, "2026-01-01T12:20:00Z"),
                                 ann(91010, 3.0, "2026-01-01T12:20:00Z")],
                             "predictions": []},
    }
    client = MockLSClient(pages, details)
    expected = {
        "A": {"tasks_unique": 4, "annotations_total": 6, "annotations_active": 5,
              "annotations_cancelled": 1, "active_duration_ok": 3,
              "active_duration_missing": 1, "active_duration_non_positive": 1,
              "tasks_multiple_active": 2, "tasks_valid_latest": 2,  # 9002 两次 active、9004 两次 active
              "median_annotation_lead_s": 20.0, "median_task_latest_lead_s": 25.0,
              "pages_fetched": 2},
        "B": {"tasks_unique": 3, "annotations_total": 5, "annotations_active": 4,
              "annotations_cancelled": 1, "active_duration_ok": 4,
              "active_duration_missing": 0, "active_duration_non_positive": 0,
              "tasks_multiple_active": 1, "tasks_valid_latest": 3,
              "median_annotation_lead_s": 4.0, "median_task_latest_lead_s": 3.0,
              "pages_fetched": 2},
        "duplicate_task_rows_skipped": 1,
        "duplicate_annotation_ids_skipped": 1,
        "detail_requests": 7,
    }
    return client, expected


def run_self_test() -> int:
    client, exp = _mock_fixture()
    collected = {
        "A": collect_project(client, 902, "A", page_size=2, data_origin="MOCK"),
        "B": collect_project(client, 903, "B", page_size=2, data_origin="MOCK"),
    }
    summary = [summarize_group(collected[g]) for g in ("A", "B")]
    focus = build_focus_evidence(collected, 9001)
    out_dir = DEFAULT_OUT / SELFTEST_SUBDIR
    files = write_outputs(out_dir, collected, summary, focus, {
        "argv": sys.argv,
        "projects": {"A": 902, "B": 903},
        "page_size": 2,
        "note": "MOCK 自测数据，与真实项目无关",
    }, data_origin="MOCK")

    failures: list[str] = []

    def check(name: str, got: Any, want: Any) -> None:
        if got != want:
            failures.append(f"{name}: got={got!r} want={want!r}")

    for g in ("A", "B"):
        s = summary[0] if g == "A" else summary[1]
        for k, want in exp[g].items():
            if k == "pages_fetched":
                check(f"{g}.pages_fetched", s["pagination"]["pages_fetched"], want)
            else:
                check(f"{g}.{k}", s[k], want)

    check("integrity.duplicate_task_rows_skipped_total",
          sum(c["pagination"]["duplicate_task_rows_skipped"] for c in collected.values()),
          exp["duplicate_task_rows_skipped"])
    check("integrity.duplicate_annotation_ids_skipped_total",
          sum(c["duplicate_annotation_ids_skipped"] for c in collected.values()),
          exp["duplicate_annotation_ids_skipped"])
    check("integrity.detail_requests_total",
          sum(c["detail_requests"] for c in collected.values()), exp["detail_requests"])
    check("focus.found_in_queried_projects", focus["found_in_queried_projects"], True)
    check("focus.memberships_len", len(focus["memberships"]), 1)

    # 输出文件存在性与标记检查
    for p in (files["events_csv"], files["tasks_csv"], files["summary_json"],
              files["summary_csv"], files["focus_json"]):
        if not Path(p).exists():
            failures.append(f"缺少输出文件 {p}")
    # 任务文本 / 标注结果不得落盘
    for p in (files["events_csv"], files["tasks_csv"], files["summary_json"],
              files["focus_json"]):
        if Path(p).exists():
            txt = Path(p).read_text(encoding="utf-8-sig")
            if "MOCK_RESULT_SHOULD_NOT_BE_WRITTEN" in txt:
                failures.append(f"标注结果内容泄漏到 {p}")
    sj = json.loads(Path(files["summary_json"]).read_text(encoding="utf-8"))
    check("summary.mock_selftest", sj.get("mock_selftest"), True)
    check("summary.data_origin", sj.get("data_origin"), "MOCK")

    print("=== timing_api.py 自测（全部为 MOCK 模拟数据） ===")
    for s in summary:
        print(f"[{s['group']}] project={s['project_id']} 任务={s['tasks_unique']} "
              f"标注={s['annotations_total']}（active={s['annotations_active']}, "
              f"cancelled={s['annotations_cancelled']}; ok={s['active_duration_ok']}, "
              f"missing={s['active_duration_missing']}, "
              f"non_positive={s['active_duration_non_positive']}） "
              f"中位(事件)={s['median_annotation_lead_s']} "
              f"中位(任务最新)={s['median_task_latest_lead_s']}")
    print(f"分页页数 A={collected['A']['pagination']['pages_fetched']} "
          f"B={collected['B']['pagination']['pages_fetched']}; "
          f"跨页重复任务跳过={exp['duplicate_task_rows_skipped']}; "
          f"重复标注ID跳过={exp['duplicate_annotation_ids_skipped']}; "
          f"详情请求={exp['detail_requests']}")
    if failures:
        print("SELFTEST FAIL: " + " | ".join(failures))
        return 1
    print("SELFTEST PASS: 分页 / 缺耗时 / 非正值 / 取消提交 / 重复任务与重复标注ID / "
          "多次提交（事件级与任务级中位数）均符合预期")
    print("输出文件（均带 mock_ 前缀，位于 " + str(out_dir) + "）：")
    for k in ("events_csv", "tasks_csv", "summary_json", "summary_csv", "focus_json"):
        print("  -", files[k])
    return 0


# ---------------------------------------------------------------------------
# 在线只读运行
# ---------------------------------------------------------------------------
def run_live(project_a: int, project_b: int, page_size: int,
             out_dir: Path, focus_task: int) -> int:
    try:
        client = LSClient.from_env()
    except Exception as e:  # noqa: BLE001
        print(f"无法加载 Label Studio 客户端配置：{e}")
        print("未做线上验证，未写入任何结果文件。")
        return 2

    try:
        # 只发 GET；若服务未启动，这里会抛连接错误
        collected = {
            "A": collect_project(client, project_a, "A", page_size, "API_LIVE"),
            "B": collect_project(client, project_b, "B", page_size, "API_LIVE"),
        }
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        # 只输出简短错误类别，避免任何可能的敏感细节
        print("无法通过只读 API 访问 Label Studio："
              f"{type(e).__name__}: {msg[:160]}")
        print("未做线上验证，未写入任何结果文件。")
        return 2

    groups_summary = [summarize_group(collected[g]) for g in ("A", "B")]
    focus = build_focus_evidence(collected, focus_task)
    meta = {
        "argv": sys.argv,
        "projects": {"A": project_a, "B": project_b},
        "page_size": page_size,
        "note": "公开只读 API 实际采集结果",
    }
    files = write_outputs(out_dir, collected, groups_summary, focus, meta,
                          data_origin="API_LIVE")

    print("=== Label Studio 公开只读 API 计时采集（API_LIVE） ===")
    for s in groups_summary:
        print(f"[{s['group']}] project={s['project_id']} 任务={s['tasks_unique']} "
              f"标注={s['annotations_total']}（active={s['annotations_active']}, "
              f"cancelled={s['annotations_cancelled']}; ok={s['active_duration_ok']}, "
              f"missing={s['active_duration_missing']}, "
              f"non_positive={s['active_duration_non_positive']}） "
              f"中位(事件)={s['median_annotation_lead_s']} "
              f"中位(任务最新)={s['median_task_latest_lead_s']}")
    print(f"focus task {focus_task}: found={focus['found_in_queried_projects']} "
          f"memberships={len(focus['memberships'])}")
    print("输出文件：")
    for k in ("events_csv", "tasks_csv", "summary_json", "summary_csv", "focus_json"):
        print("  -", files[k])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Label Studio 公开只读 API 计时（只读）")
    ap.add_argument("--self-test", action="store_true",
                    help="脱离服务用 MOCK 数据自测分页/缺值/重复/中位数")
    ap.add_argument("--project-a", type=int, default=2, help="A 组项目号，默认 2")
    ap.add_argument("--project-b", type=int, default=3, help="B 组项目号，默认 3")
    ap.add_argument("--page-size", type=int, default=100, help="分页大小，默认 100")
    ap.add_argument("--focus-task", type=int, default=34, help="只报告可核实证据的任务号，默认 34")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出目录")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.page_size <= 0:
        print("--page-size 必须为正整数")
        return 1
    return run_live(args.project_a, args.project_b, args.page_size, args.out,
                    args.focus_task)


if __name__ == "__main__":
    raise SystemExit(main())
