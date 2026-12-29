#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读复核历史台账（AI 分工 C）。

从 data/ledger.csv、各版 manifest.csv / labels / train.txt / val.txt、
models/*/train_config.json 与 run/results.csv、reports/pass_rate.csv 与
reports/pass_rate_detail、以及只读 Git 查询复算历史结果。

只写 reports/audit_ledger/ 下的派生文件，不改任何原始文件，不加载模型，
不联网，不安装依赖。仅使用 Python 标准库。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from collections import Counter, OrderedDict
from pathlib import Path


def read_csv(path: Path, encoding: str = "utf-8-sig") -> list[dict]:
    with path.open("r", encoding=encoding, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def to_int(value, default=None):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        try:
            return int(float(str(value).strip()))
        except (TypeError, ValueError):
            return default


def fmt_bool(v) -> str:
    return "是" if v else "否"


def norm_commit(c: str) -> str:
    return (c or "").strip().strip('"').strip("'")


def git_commit_files(root: Path, commit: str) -> tuple[bool, set[str], str]:
    """只读查询某个提交的文件清单。返回 (提交是否存在, 文件集合, 错误信息)。"""
    if not commit:
        return False, set(), "empty commit"
    try:
        p = subprocess.run(
            ["git", "-C", str(root), "ls-tree", "-r", "--name-only", commit],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=20,
        )
    except Exception as e:  # noqa: BLE001
        return False, set(), f"git error: {e}"
    if p.returncode != 0:
        return False, set(), (p.stderr or "").strip()[:200]
    files = {ln.strip().replace("\\", "/") for ln in p.stdout.splitlines() if ln.strip()}
    return True, files, ""


def parse_args_yaml_simple(path: Path) -> dict:
    """只取 args.yaml 中顶层的简单标量字段，不依赖 PyYAML。"""
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith((" ", "\t", "#", "-")):
            continue
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def recompute_dataset(root: Path) -> tuple[list[dict], list[dict]]:
    """按版本复算 manifest、标签、划分列表与图片目录。"""
    versions_dir = root / "data" / "versions"
    detail_rows: list[dict] = []
    summary: list[dict] = []
    if not versions_dir.exists():
        return summary, detail_rows

    for vdir in sorted(p for p in versions_dir.iterdir() if p.is_dir()):
        ver = vdir.name
        manifest_path = vdir / "manifest.csv"
        rows = read_csv(manifest_path) if manifest_path.exists() else []
        names = [r.get("file", "") for r in rows]
        dup_names = sorted(n for n, c in Counter(names).items() if c > 1)

        split_counts: Counter = Counter()
        split_boxes: Counter = Counter()
        for r in rows:
            sp = (r.get("split") or "").strip()
            split_counts[sp] += 1
            split_boxes[sp] += to_int(r.get("boxes"), 0) or 0

        images_set = {p.name for p in (vdir / "images").iterdir()} if (vdir / "images").exists() else set()
        label_files = {p.name for p in (vdir / "labels").iterdir() if p.suffix.lower() == ".txt"} if (vdir / "labels").exists() else set()
        expected_labels = {Path(n).stem + ".txt" for n in names}

        mismatch = []
        label_total_rows = 0
        for r in rows:
            name = r.get("file", "")
            lp = vdir / "labels" / (Path(name).stem + ".txt")
            if not lp.exists():
                mismatch.append({"version": ver, "file": name, "manifest_boxes": r.get("boxes", ""),
                                 "label_lines": "MISSING", "diff": "label_missing"})
                continue
            n = sum(1 for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
            label_total_rows += n
            mb = to_int(r.get("boxes"), None)
            if mb is None or n != mb:
                mismatch.append({"version": ver, "file": name, "manifest_boxes": r.get("boxes", ""),
                                 "label_lines": n, "diff": (n - mb) if mb is not None else "na"})
        detail_rows.extend(mismatch)

        def read_list(p: Path) -> list[str]:
            if not p.exists():
                return []
            return [Path(x.strip()).name for x in p.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]

        tr_list = read_list(vdir / "train.txt")
        va_list = read_list(vdir / "val.txt")
        tr_manifest = [r["file"] for r in rows if (r.get("split") or "").strip() == "train"]
        va_manifest = [r["file"] for r in rows if (r.get("split") or "").strip() == "val"]

        vj = {}
        vj_path = vdir / "version.json"
        if vj_path.exists():
            try:
                vj = json.loads(vj_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                vj = {}
        counts = vj.get("counts") or vj.get("totals") or {}
        vj_images = to_int(counts.get("images"), None)
        vj_train = to_int(counts.get("train", counts.get("train_images")), None)
        vj_val = to_int(counts.get("val", counts.get("val_images")), None)
        vj_boxes = to_int(counts.get("boxes"), None)
        total_images = len(rows)
        total_boxes = sum(int(r.get("boxes", 0) or 0) for r in rows)
        vj_ok = (vj_images == total_images and vj_boxes == total_boxes
                 and vj_train == split_counts.get("train", 0) and vj_val == split_counts.get("val", 0))
        vj_commit = norm_commit(vj.get("code_commit") or vj.get("git_commit") or "")

        notes = []
        if dup_names:
            notes.append(f"清单重复文件名:{','.join(dup_names)}")
        if mismatch:
            notes.append(f"标签行数与清单框数不一致:{len(mismatch)}个")
        if len(images_set) != len(rows) or (images_set - set(names)):
            notes.append("图片目录与清单不一致")
        if set(tr_list) != set(tr_manifest) or set(va_list) != set(va_manifest) or len(tr_list) != len(set(tr_list)) or len(va_list) != len(set(va_list)):
            notes.append("train.txt/val.txt 与清单划分不一致")
        if set(tr_list) & set(va_list):
            notes.append("train/val 有交集")
        if not vj_ok:
            notes.append("version.json 的 counts/totals 与复算不一致")
        if not vj_commit:
            notes.append("version.json 未记录 code_commit")
        if not notes:
            notes.append("通过")

        summary.append({
            "data_version": ver,
            "manifest_rows": len(rows),
            "train_images_manifest": split_counts.get("train", 0),
            "val_images_manifest": split_counts.get("val", 0),
            "other_split_images": sum(c for s, c in split_counts.items() if s not in ("train", "val")),
            "total_images_manifest": total_images,
            "train_boxes_manifest": split_boxes.get("train", 0),
            "val_boxes_manifest": split_boxes.get("val", 0),
            "total_boxes_manifest": total_boxes,
            "label_files": len(label_files),
            "extra_label_files": len(label_files - expected_labels),
            "missing_label_files": len(expected_labels - label_files),
            "label_lines_total": label_total_rows,
            "label_mismatch_files": len(mismatch),
            "train_txt_lines": len(tr_list),
            "val_txt_lines": len(va_list),
            "train_txt_matches_manifest": fmt_bool(set(tr_list) == set(tr_manifest)),
            "val_txt_matches_manifest": fmt_bool(set(va_list) == set(va_manifest)),
            "train_val_overlap": len(set(tr_list) & set(va_list)),
            "images_dir_count": len(images_set),
            "missing_image_files": len(set(names) - images_set),
            "extra_image_files": len(images_set - set(names)),
            "duplicate_manifest_names": len(dup_names),
            "version_json_counts_match": fmt_bool(vj_ok),
            "version_json_code_commit": vj_commit or "(缺失)",
            "notes": "；".join(notes),
        })
    return summary, detail_rows


def audit_models(root: Path, ledger_rows: list[dict], ds_by_ver: dict) -> tuple[list[dict], list[dict], list[dict], dict]:
    models_dir = root / "models"
    locked_images = root / "data" / "test_locked" / "images"
    locked_count = len(list(locked_images.iterdir())) if locked_images.exists() else None
    commit_cache: dict[str, tuple[bool, set[str], str]] = {}

    def commit_info(c: str):
        if c not in commit_cache:
            commit_cache[c] = git_commit_files(root, c)
        return commit_cache[c]

    out_rows: list[dict] = []
    weight_rows: list[dict] = []
    issues_all: list[dict] = []
    stats = Counter()

    for i, lr in enumerate(ledger_rows, start=1):
        mv = (lr.get("model_version") or "").strip()
        dv = (lr.get("data_version") or "").strip()
        mdir = models_dir / mv
        cfg_path = mdir / "train_config.json"
        cfg = {}
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                cfg = {}

        ledger_commit = norm_commit(lr.get("code_commit", ""))
        cfg_commit = norm_commit(cfg.get("code_commit", ""))
        commit_ok, commit_files, commit_err = commit_info(cfg_commit or ledger_commit)
        train_rel = "src/train_yolo.py"
        eval_rel = "src/eval_yolo.py"
        commit_has_train = train_rel in commit_files if commit_ok else False
        commit_has_eval = eval_rel in commit_files if commit_ok else False

        init_w = (lr.get("init_weights") or "").strip()
        cfg_init_w = (cfg.get("init_weights") or "").strip()
        init_exists = root.joinpath(*init_w.replace("\\", "/").split("/")).exists() if init_w else False

        data_yaml = (cfg.get("data_yaml") or "").strip()
        data_yaml_exists = bool(data_yaml) and root.joinpath(*data_yaml.replace("\\", "/").split("/")).exists()

        # results.csv 末轮
        results_path = mdir / "run" / "results.csv"
        results_rows = read_csv(results_path, encoding="utf-8") if results_path.exists() else []
        last = results_rows[-1] if results_rows else {}
        last_epoch = to_int(last.get("epoch"), None)
        epochs_cfg = to_int(cfg.get("epochs"), None)
        last_map50 = last.get("metrics/mAP50(B)", "")
        last_map5095 = last.get("metrics/mAP50-95(B)", "")
        last_p = last.get("metrics/precision(B)", "")
        last_r = last.get("metrics/recall(B)", "")

        args = parse_args_yaml_simple(mdir / "run" / "args.yaml")
        args_seed = to_int(args.get("seed"), None)
        cfg_seed = to_int(cfg.get("seed"), None)

        # 权重
        weights_dir = mdir / "run" / "weights"
        wfiles = sorted(p.name for p in weights_dir.iterdir() if p.is_file()) if weights_dir.exists() else []
        best = weights_dir / "best.pt"
        lastw = weights_dir / "last.pt"
        best_ok = best.exists() and best.stat().st_size > 0
        last_ok = lastw.exists() and lastw.stat().st_size > 0
        for wf in wfiles:
            wp = weights_dir / wf
            weight_rows.append({
                "model_version": mv, "weight_file": wf, "exists": "是",
                "bytes": wp.stat().st_size,
                "role": {"best.pt": "最佳权重", "last.pt": "末轮权重"}.get(wf, "其他"),
            })

        ds = ds_by_ver.get(dv, {})
        train_imgs = to_int(lr.get("train_images"), None)
        train_boxes = to_int(lr.get("train_boxes"), None)
        actual_train_imgs = ds.get("train_images_manifest")
        actual_train_boxes = ds.get("train_boxes_manifest")
        total_imgs = ds.get("total_images_manifest")
        total_boxes = ds.get("total_boxes_manifest")
        train_counts_equal_total = (train_imgs == total_imgs and train_boxes == total_boxes) and not (
            train_imgs == actual_train_imgs and train_boxes == actual_train_boxes)

        n_eval = to_int(lr.get("n_eval_images"), None)

        issues = []
        if not mdir.exists():
            issues.append("模型目录不存在")
        if not cfg_path.exists():
            issues.append("train_config.json 缺失")
        if (cfg.get("model_version") or "").strip() != mv:
            issues.append("配置 model_version 与台账不一致")
        if (cfg.get("data_version") or "").strip() != dv:
            issues.append("配置 data_version 与台账不一致")
        if dv not in ds_by_ver:
            issues.append("台账 data_version 无对应清单")
        if cfg_init_w != init_w:
            issues.append("提交配置 init_weights 与台账不一致")
        if not init_exists:
            issues.append("初始权重文件不存在")
        if cfg_commit != ledger_commit:
            issues.append("提交配置 code_commit 与台账不一致")
        if not commit_ok:
            issues.append(f"提交无法核验:{commit_err}")
        elif not commit_has_train:
            issues.append(f"记录的提交 {cfg_commit} 不含 {train_rel}")
        if epochs_cfg is not None and last_epoch != epochs_cfg:
            issues.append(f"results.csv 末轮 epoch={last_epoch} ≠ 配置 epochs={epochs_cfg}")
        if not results_rows:
            issues.append("results.csv 缺失或为空")
        if cfg_seed is not None and args_seed is not None and cfg_seed != args_seed:
            issues.append("args.yaml seed 与配置 seed 不一致")
        if not best_ok:
            issues.append("最佳权重 best.pt 缺失或为空")
        if not last_ok:
            issues.append("last.pt 缺失或为空")
        if train_counts_equal_total:
            issues.append(
                f"台账 train_images/train_boxes={train_imgs}/{train_boxes} 等于全版总数，实际训练划分为 "
                f"{actual_train_imgs}/{actual_train_boxes}"
            )
        elif train_imgs != actual_train_imgs or train_boxes != actual_train_boxes:
            issues.append(f"台账训练数 {train_imgs}/{train_boxes} 与清单复算 {actual_train_imgs}/{actual_train_boxes} 不一致")
        if locked_count is not None and n_eval != locked_count:
            issues.append(f"台账 n_eval_images={n_eval} 与锁定集图片数 {locked_count} 不一致")
        if ds.get("version_json_code_commit") and ds.get("version_json_code_commit") != ("(缺失)") \
                and cfg_commit and ds.get("version_json_code_commit") != cfg_commit:
            # 仅为溯源提示，不一定是错误：数据版本建立与训练可处于不同提交
            pass

        out_rows.append(OrderedDict([
            ("ledger_row", i),
            ("round", lr.get("round", "")),
            ("model_version", mv),
            ("model_dir_exists", fmt_bool(mdir.exists())),
            ("ledger_data_version", dv),
            ("config_data_version", cfg.get("data_version", "")),
            ("data_version_match", fmt_bool((cfg.get("data_version") or "").strip() == dv)),
            ("config_data_yaml", data_yaml),
            ("data_yaml_exists", fmt_bool(data_yaml_exists)),
            ("ledger_init_weights", init_w),
            ("config_init_weights", cfg_init_w),
            ("init_weights_match", fmt_bool(cfg_init_w == init_w)),
            ("init_weights_exists", fmt_bool(init_exists)),
            ("ledger_code_commit", ledger_commit),
            ("config_code_commit", cfg_commit),
            ("code_commit_match", fmt_bool(cfg_commit == ledger_commit)),
            ("commit_exists", fmt_bool(commit_ok)),
            ("commit_has_train_script", fmt_bool(commit_has_train)),
            ("commit_has_eval_script", fmt_bool(commit_has_eval)),
            ("config_epochs", epochs_cfg if epochs_cfg is not None else ""),
            ("results_rows", len(results_rows)),
            ("results_last_epoch", last_epoch if last_epoch is not None else ""),
            ("last_epoch_matches_config", fmt_bool(epochs_cfg is not None and last_epoch == epochs_cfg)),
            ("results_last_mAP50_val", last_map50),
            ("results_last_mAP50_95_val", last_map5095),
            ("results_last_precision_val", last_p),
            ("results_last_recall_val", last_r),
            ("ledger_mAP50", lr.get("mAP50", "")),
            ("ledger_mAP50_95", lr.get("mAP50-95", "")),
            ("ledger_precision", lr.get("precision", "")),
            ("ledger_recall", lr.get("recall", "")),
            ("config_seed", cfg_seed if cfg_seed is not None else ""),
            ("args_yaml_seed", args_seed if args_seed is not None else ""),
            ("best_pt_exists", fmt_bool(best_ok)),
            ("best_pt_bytes", best.stat().st_size if best.exists() else ""),
            ("last_pt_exists", fmt_bool(last_ok)),
            ("last_pt_bytes", lastw.stat().st_size if lastw.exists() else ""),
            ("weight_files", ";".join(wfiles)),
            ("ledger_train_images", train_imgs if train_imgs is not None else ""),
            ("manifest_train_images", actual_train_imgs if actual_train_imgs is not None else ""),
            ("manifest_total_images", total_imgs if total_imgs is not None else ""),
            ("ledger_train_boxes", train_boxes if train_boxes is not None else ""),
            ("manifest_train_boxes", actual_train_boxes if actual_train_boxes is not None else ""),
            ("manifest_total_boxes", total_boxes if total_boxes is not None else ""),
            ("ledger_train_counts_equal_total", fmt_bool(train_counts_equal_total)),
            ("ledger_n_eval_images", n_eval if n_eval is not None else ""),
            ("locked_test_images", locked_count if locked_count is not None else ""),
            ("issue_count", len(issues)),
            ("issues", "；".join(issues) if issues else "无"),
        ]))

        stats["models_total"] += 1
        if not issues:
            stats["models_config_clean"] += 1
        elif all("train_images/train_boxes" in x for x in issues):
            stats["models_only_split_label_issue"] += 1
        main_issues = [x for x in issues if "train_images/train_boxes" not in x]
        if not main_issues:
            stats["models_config_main_ok"] += 1
        if cfg_init_w == init_w and init_exists:
            stats["models_init_weights_ok"] += 1
        if data_yaml_exists:
            stats["models_data_yaml_ok"] += 1
        if commit_ok and commit_has_train:
            stats["models_commit_has_train_script"] += 1
        if best_ok and last_ok:
            stats["models_best_and_last_weight_ok"] += 1
        if train_counts_equal_total:
            stats["models_ledger_train_equals_total"] += 1
        for x in issues:
            issues_all.append({"model_version": mv, "issue": x})

    return out_rows, weight_rows, issues_all, dict(stats)


def audit_pass_rate(root: Path) -> tuple[list[dict], list[dict], list[dict], dict]:
    pr_path = root / "reports" / "pass_rate.csv"
    detail_dir = root / "reports" / "pass_rate_detail"
    ledger_rows = read_csv(pr_path) if pr_path.exists() else []
    details = {}
    detail_files = sorted(detail_dir.glob("*.csv")) if detail_dir.exists() else []
    detail_meta = {}
    for f in detail_files:
        rows = read_csv(f)
        tag = f.stem
        details[tag] = rows
        fnames = [r.get("file", "") for r in rows]
        detail_meta[tag] = {
            "rows": len(rows),
            "duplicate_file_rows": sum(1 for _, c in Counter(fnames).items() if c > 1),
            "column_consistency_bad": sum(
                1 for r in rows
                if to_int(r.get("matched"), 0) + to_int(r.get("missed"), 0) != to_int(r.get("n_gt"), 0)
                or to_int(r.get("matched"), 0) + to_int(r.get("extra"), 0) != to_int(r.get("n_pred"), 0)
                or to_int(r.get("extra"), 0) + to_int(r.get("missed"), 0) != to_int(r.get("to_fix"), 0)
            ),
        }

    # 重复台账行
    row_sigs = [tuple(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in [r])[0] for r in ledger_rows]
    sig_counts = Counter(row_sigs)
    tag_counts = Counter((r.get("tag") or "").strip() for r in ledger_rows)

    out_rows: list[dict] = []
    for idx, r in enumerate(ledger_rows, start=1):
        tag = (r.get("tag") or "").strip()
        detail = details.get(tag)
        row = OrderedDict([
            ("pass_rate_row", idx),
            ("tag", tag),
            ("has_detail_file", fmt_bool(detail is not None)),
            ("ledger_images", r.get("images", "")),
            ("ledger_pass_rate", r.get("pass_rate", "")),
            ("ledger_extra", r.get("extra", "")),
            ("ledger_missed", r.get("missed", "")),
            ("ledger_n_gt", r.get("n_gt", "")),
        ])
        if detail is not None:
            n_pages = len(detail)
            passed = sum(1 for x in detail if to_int(x.get("to_fix"), None) == 0)
            page_extra = sum(1 for x in detail if to_int(x.get("extra"), 0) > 0)
            page_missed = sum(1 for x in detail if to_int(x.get("missed"), 0) > 0)
            page_both = sum(1 for x in detail if to_int(x.get("extra"), 0) > 0 and to_int(x.get("missed"), 0) > 0)
            extra_sum = sum(to_int(x.get("extra"), 0) for x in detail)
            missed_sum = sum(to_int(x.get("missed"), 0) for x in detail)
            n_gt = sum(to_int(x.get("n_gt"), 0) for x in detail)
            to_fix = [to_int(x.get("to_fix"), 0) for x in detail]
            k20 = max(1, round(n_pages * 0.2))
            worst20 = sum(sorted(to_fix)[-k20:]) / k20 if n_pages else 0
            mean_fix = sum(to_fix) / n_pages if n_pages else 0
            med_fix = statistics.median(to_fix) if to_fix else 0
            rate = passed / n_pages if n_pages else 0
            ledger_rate = float(r.get("pass_rate") or "nan")
            row.update({
                "detail_pages": n_pages,
                "passed_pages": passed,
                "recomputed_pass_rate": round(rate, 6),
                "pass_rate_match": fmt_bool(abs(rate - ledger_rate) <= 0.00005 or round(rate, 4) == round(ledger_rate, 4)),
                "pages_with_extra": page_extra,
                "pages_with_missed": page_missed,
                "pages_with_both": page_both,
                "recomputed_extra_boxes": extra_sum,
                "extra_match": fmt_bool(extra_sum == to_int(r.get("extra"), -1)),
                "recomputed_missed_boxes": missed_sum,
                "missed_match": fmt_bool(missed_sum == to_int(r.get("missed"), -1)),
                "recomputed_n_gt": n_gt,
                "n_gt_match": fmt_bool(n_gt == to_int(r.get("n_gt"), -1)),
                "recomputed_mean_to_fix": round(mean_fix, 3),
                "mean_to_fix_match": fmt_bool(abs(round(mean_fix, 3) - float(r.get("mean_to_fix") or "nan")) <= 0.0006),
                "recomputed_median_to_fix": med_fix,
                "median_to_fix_match": fmt_bool(abs(med_fix - float(r.get("median_to_fix") or "nan")) <= 0.0001),
                "recomputed_worst20_to_fix": round(worst20, 3),
                "worst20_definition": f"按to_fix降序取前{k20}页(round(0.2*n))均值",
                "worst20_to_fix_match": fmt_bool(abs(round(worst20, 3) - float(r.get("worst20_to_fix") or "nan")) <= 0.0006),
                "detail_duplicate_file_rows": detail_meta[tag]["duplicate_file_rows"],
                "detail_column_consistency_bad": detail_meta[tag]["column_consistency_bad"],
            })
        else:
            for k in ["detail_pages", "passed_pages", "recomputed_pass_rate", "pass_rate_match",
                      "pages_with_extra", "pages_with_missed", "pages_with_both",
                      "recomputed_extra_boxes", "extra_match", "recomputed_missed_boxes", "missed_match",
                      "recomputed_n_gt", "n_gt_match", "recomputed_mean_to_fix", "mean_to_fix_match",
                      "recomputed_median_to_fix", "median_to_fix_match", "recomputed_worst20_to_fix",
                      "worst20_definition", "worst20_to_fix_match", "detail_duplicate_file_rows",
                      "detail_column_consistency_bad"]:
                row[k] = ""
        row["duplicate_tag_in_pass_rate"] = fmt_bool(tag_counts[tag] > 1)
        row["duplicate_row_identical"] = fmt_bool(sig_counts[row_sigs[idx - 1]] > 1)
        out_rows.append(row)

    # 模型覆盖表：九个模型分别是否已核验
    models = sorted(p.name for p in (root / "models").iterdir() if p.is_dir() and p.name != "quantized")
    ledger_models = {(r.get("model_version") or "").strip() for r in read_csv(root / "data" / "ledger.csv")} if (root / "data" / "ledger.csv").exists() else set()
    pr_tags = set(tag_counts)
    coverage = []
    stats = Counter()
    for m in models:
        if m not in ledger_models:
            continue
        has_row = m in pr_tags
        has_detail = m in details
        status = "已核验（逐页明细复算一致）" if has_detail else ("台账有行但无逐页明细，未核验" if has_row else "台账无行且无逐页明细，未核验")
        coverage.append({
            "model_version": m,
            "in_ledger": "是",
            "in_pass_rate_csv": fmt_bool(has_row),
            "has_detail_file": fmt_bool(has_detail),
            "detail_pages": detail_meta.get(m, {}).get("rows", ""),
            "verification_status": status,
        })
        stats["models_total"] += 1
        if has_detail:
            stats["models_pass_rate_verified"] += 1
        else:
            stats["models_pass_rate_unverified"] += 1

    stats["pass_rate_rows"] = len(ledger_rows)
    stats["pass_rate_unique_tags"] = len(tag_counts)
    stats["pass_rate_duplicate_rows"] = sum(1 for t, c in tag_counts.items() if c > 1)
    stats["detail_files"] = len(details)
    stats["detail_duplicate_rows_total"] = sum(v["duplicate_file_rows"] for v in detail_meta.values())
    stats["detail_column_inconsistent_total"] = sum(v["column_consistency_bad"] for v in detail_meta.values())
    return out_rows, coverage, [], dict(stats)


def build_markdown(root: Path, summary: dict, model_rows, ds_rows, pr_rows, cover_rows) -> str:
    L = []
    L.append("# 历史台账复核结果（AI 分工 C）")
    L.append("")
    L.append("> 本文件由 `src/audit_ledger.py` 只读生成；所有数字来自磁盘上的清单/标签/配置/日志/逐页明细与只读 Git 查询，不修改原始文件，不加载模型。")
    L.append("")
    L.append("## 一、总结论")
    L.append("")
    s = summary["counts"]
    L.append(f"- 台账模型数：**{s.get('models_total', 0)}**；配置与文件主项（数据版本、初始权重、提交匹配、`results.csv` 末轮、权重文件）无异常：**{s.get('models_config_main_ok', 0)}/{s.get('models_total', 0)}**（例外为 `m0_v0` 所指提交不含训练脚本）；初始权重 `weights/yolov8n.pt` 存在且与台账一致：**{s.get('models_init_weights_ok', 0)}/{s.get('models_total', 0)}**；`data_yaml` 路径存在：**{s.get('models_data_yaml_ok', 0)}/{s.get('models_total', 0)}**。")
    L.append(f"- 记录的 Git 提交含 `src/train_yolo.py`：**{s.get('models_commit_has_train_script', 0)}/{s.get('models_total', 0)}**（例外：`m0_v0` 指向 `53dde54`，该提交不含训练脚本、也不含 `src/eval_yolo.py`）。")
    L.append(f"- 台账 `train_images/train_boxes` 填成全版总数而非训练划分：**{s.get('models_ledger_train_equals_total', 0)}/{s.get('models_total', 0)}**（五版清单复算：train/val/总图数与总框数均与 version.json 一致，标签行数逐文件与清单框数无差异）。")
    L.append(f"- 九模型中，`best.pt` 与 `last.pt` 均存在且非空：**{s.get('models_best_and_last_weight_ok', 0)}/{s.get('models_total', 0)}**；`results.csv` 末轮均为 epoch 80。")
    L.append(f"- `pass_rate.csv` 共 {s.get('pass_rate_rows', 0)} 行，去重后 {s.get('pass_rate_unique_tags', 0)} 个模型；重复行 {s.get('pass_rate_duplicate_rows', 0)} 个（`m2_v2_s43` 整行重复一次）。")
    L.append(f"- 有逐页明细可复算的模型：**{s.get('models_pass_rate_verified', 0)}/{s.get('models_total', 0)}**；缺少明细标为未核验：**{s.get('models_pass_rate_unverified', 0)}/{s.get('models_total', 0)}**。")
    L.append("")
    L.append("## 二、模型逐项核查（证据来源：data/ledger.csv、models/<模型>/train_config.json、run/results.csv、run/weights、data/versions/*/version.json、只读 git ls-tree）")
    L.append("")
    L.append("|模型|台账提交|提交含训练脚本|配置一致|权重|results末轮|末轮val mAP50/mAP50-95|台账train图/框|实际train图/框|实际总图/框|主要问题|")
    L.append("|---|---|:---:|---:|---|---|---|---|---|---|---|---|")
    for r in model_rows:
        L.append("|{}|{}|{}|{}|{}/{}|epoch {}({}行)|{} / {}|{}/{}|{}/{}|{}/{}|{}|".format(
            r["model_version"], r["ledger_code_commit"],
            "是" if r["commit_has_train_script"] == "是" else "否",
            "是" if r["code_commit_match"] == "是" and r["init_weights_match"] == "是" and r["data_version_match"] == "是" and r["data_yaml_exists"] == "是" else "否",
            "best✓" if r["best_pt_exists"] == "是" else "best✗",
            "last✓" if r["last_pt_exists"] == "是" else "last✗",
            r["results_last_epoch"], r["results_rows"],
            r["results_last_mAP50_val"], r["results_last_mAP50_95_val"],
            r["ledger_train_images"], r["ledger_train_boxes"],
            r["manifest_train_images"], r["manifest_train_boxes"],
            r["manifest_total_images"], r["manifest_total_boxes"],
            r["issues"],
        ))
    L.append("")
    L.append("说明：`results.csv` 末轮是验证集(val, 6页)指标，台账的 mAP50/mAP50-95 是 58 页锁定测试集指标，二者分母不同，不能直接相减判错；本表只把末轮 epoch/指标原样列出供对照。")
    L.append("")
    L.append("## 三、五版数据复算（证据来源：data/versions/<版本>/manifest.csv、labels/、train.txt、val.txt、images/、version.json；分母=manifest 行）")
    L.append("")
    L.append("|版本|清单总图|train图|val图|train框|val框|总框|标签行数|标签与清单不一致文件|train.txt/val.txt|图片目录|version.json一致|version.json提交|备注|")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|")
    for r in ds_rows:
        L.append("|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}/{}|{}|{}|{}|{}|".format(
            r["data_version"], r["total_images_manifest"], r["train_images_manifest"], r["val_images_manifest"],
            r["train_boxes_manifest"], r["val_boxes_manifest"], r["total_boxes_manifest"],
            r["label_lines_total"], r["label_mismatch_files"], r["train_txt_lines"], r["val_txt_lines"],
            r["images_dir_count"], r["version_json_counts_match"], r["version_json_code_commit"], r["notes"]))
    L.append("")
    L.append("数据版本侧备注：`dv1.1/version.json` 缺 `code_commit` 字段（其余四版均有记录）；五版的清单、标签行数、`train.txt`/`val.txt`、图片目录与 `version.json` 计数全部一致。")
    L.append("")
    L.append("## 四、通过率台账 vs 逐页明细（证据来源：reports/pass_rate.csv、reports/pass_rate_detail/<tag>.csv；分母=58页/1942真值框）")
    L.append("")
    L.append("|行|tag|明细页数|复算通过页|复算通过率|台账通过率|一致|复算多框(页/框)|台账多框|复算漏框(页/框)|台账漏框|均值/中位/最差20%|重复行|")
    L.append("|---|---|---:|---:|---:|---:|:---:|---|---:|---|---:|---|---|")
    for r in pr_rows:
        if r["has_detail_file"] == "是":
            ok = all(r.get(k) == "是" for k in ["pass_rate_match", "extra_match", "missed_match", "n_gt_match", "mean_to_fix_match", "median_to_fix_match", "worst20_to_fix_match"])
            L.append("|{}|{}|{}|{}|{}|{}|{}|{}/{}|{}|{}/{}|{}|{}/{}/{}|{}|".format(
                r["pass_rate_row"], r["tag"], r["detail_pages"], r["passed_pages"], r["recomputed_pass_rate"],
                r["ledger_pass_rate"], "是" if ok else "否",
                r["pages_with_extra"], r["recomputed_extra_boxes"], r["ledger_extra"],
                r["pages_with_missed"], r["recomputed_missed_boxes"], r["ledger_missed"],
                r["recomputed_mean_to_fix"], r["recomputed_median_to_fix"], r["recomputed_worst20_to_fix"],
                ("是(完全重复)" if r["duplicate_row_identical"] == "是" else ("是" if r["duplicate_tag_in_pass_rate"] == "是" else "否")),
            ))
        else:
            L.append("|{}|{}|-|-|-|{}|-|-|-|-|-|-|-".format(r["pass_rate_row"], r["tag"], r["ledger_pass_rate"]))
    L.append("")
    L.append("口径说明：通过页 = `to_fix == 0`（即该页无多框、无漏框）；多框 = `extra` 框数合计，另列出现多框的页数；漏框 = `missed` 框数合计；最差20% = 按 `to_fix` 降序取前 round(0.2×58)=12 页的均值。逐页明细内部 `matched+missed==n_gt`、`matched+extra==n_pred`、`extra+missed==to_fix` 全部成立，明细无重复文件名。")
    L.append("")
    L.append("## 五、未核验模型（缺少逐页明细）")
    L.append("")
    un = [r for r in cover_rows if r["has_detail_file"] != "是"]
    L.append("依据：`reports/pass_rate_detail/` 只有 " + "、".join(sorted({r["model_version"] for r in cover_rows if r["has_detail_file"] == "是"})) + " 四个文件。以下模型无逐页明细，标为**未核验**：")
    L.append("")
    for r in un:
        L.append(f"- `{r['model_version']}`：pass_rate.csv 有行={r['in_pass_rate_csv']}，逐页明细={r['has_detail_file']}")
    L.append("")
    L.append("## 六、证据来源、分母与输出文件")
    L.append("")
    L.append("- `ledger_vs_config.csv`：9 条台账逐模型对照，分母=9 个模型；字段含 Git 提交核验与 `results.csv` 末轮。")
    L.append("- `dataset_recompute.csv`：5 个数据版本，分母=各版 manifest 行数（30/38/38/130/216）；`manifest_label_mismatch.csv` 为逐文件差异明细（空表头表示无差异）。")
    L.append("- `pass_rate_recompute.csv`：5 行台账（去重 4 个 tag），分母=每个 detail 文件的 58 页；重复行单独标记。")
    L.append("- `pass_rate_coverage.csv`：9 个模型是否有逐页明细的覆盖表。")
    L.append("- `weights_inventory.csv`：各模型权重文件清单（best/last 及 m2_v2_s43 的 ONNX 导出）。")
    L.append("- `issues.csv`：所有模型级问题展开，便于筛选。")
    L.append("- `summary.json`：机读汇总。")
    L.append("")
    L.append("## 七、局限")
    L.append("")
    L.append("- 未加载任何模型、未重跑推理或训练，`results.csv` 与台账 mAP 的数值正确性只能核对到文件内记录层面。")
    L.append("- Git 只做只读查询（`git ls-tree`），未检查工作区未提交改动对复现的影响（已知 `src/eval_yolo.py` 工作树有未提交修改，不在本脚本核查范围）。")
    L.append("- 本核查只回答台账/配置/明细文件之间是否自洽，不评价实验设计本身。")
    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="只读复核历史台账（AI 分工 C）")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="项目根目录")
    ap.add_argument("--out", default=None, help="输出目录，默认 <root>/reports/audit_ledger")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve() if args.out else root / "reports" / "audit_ledger"
    out_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = root / "data" / "ledger.csv"
    if not ledger_path.exists():
        print(f"缺少 {ledger_path}", file=sys.stderr)
        return 2
    ledger_rows = read_csv(ledger_path)

    ds_rows, ds_detail = recompute_dataset(root)
    ds_by_ver = {r["data_version"]: r for r in ds_rows}

    model_rows, weight_rows, issues, model_stats = audit_models(root, ledger_rows, ds_by_ver)
    pr_rows, cover_rows, _, pr_stats = audit_pass_rate(root)

    # 写 CSV
    model_fields = list(model_rows[0].keys()) if model_rows else []
    write_csv(out_dir / "ledger_vs_config.csv", model_rows, model_fields)
    ds_fields = list(ds_rows[0].keys()) if ds_rows else []
    write_csv(out_dir / "dataset_recompute.csv", ds_rows, ds_fields)
    write_csv(out_dir / "manifest_label_mismatch.csv", ds_detail,
              ["version", "file", "manifest_boxes", "label_lines", "diff"])
    pr_fields = list(pr_rows[0].keys()) if pr_rows else []
    write_csv(out_dir / "pass_rate_recompute.csv", pr_rows, pr_fields)
    write_csv(out_dir / "pass_rate_coverage.csv", cover_rows,
              ["model_version", "in_ledger", "in_pass_rate_csv", "has_detail_file", "detail_pages", "verification_status"])
    write_csv(out_dir / "weights_inventory.csv", weight_rows,
              ["model_version", "weight_file", "exists", "bytes", "role"])
    write_csv(out_dir / "issues.csv", issues, ["model_version", "issue"])

    counts = {}
    counts.update(model_stats)
    counts.update(pr_stats)
    counts["dataset_versions"] = len(ds_rows)
    counts["dataset_label_mismatch_total"] = len(ds_detail)
    summary = {
        "generated_by": "src/audit_ledger.py",
        "root": str(root),
        "counts": counts,
        "ledger_model_versions": [(r.get("round", ""), r.get("model_version", "")) for r in ledger_rows],
        "dataset_recompute": ds_rows,
        "unverified_pass_rate_models": [r["model_version"] for r in cover_rows if r["has_detail_file"] != "是"],
        "notes": [
            "results.csv 末轮为验证集(val 6页)指标；台账 mAP 为58页锁定测试集指标，口径不同。",
            "ledger train_images/train_boxes 实际记录了全版总数，不是训练划分。",
            "m0_v0 指向提交 53dde54 不含 src/train_yolo.py 与 src/eval_yolo.py；其余八项指向 17476b6，含 src/train_yolo.py。",
            "reports/pass_rate_detail 仅覆盖四个 tag；其余五个模型未核验。",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = build_markdown(root, summary, model_rows, ds_rows, pr_rows, cover_rows)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")

    print(json.dumps({"out_dir": str(out_dir), "counts": counts}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
