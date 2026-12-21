# -*- coding: utf-8 -*-
"""
run_pipeline.py — 一键运行入口
===============================
流程: 启动自检 → 按阶段执行 → 结果驱动溯源对账 → 退出码。

用法:
  python run_pipeline.py                                    # 使用 config.DEFAULT_DATA_PATH
  python run_pipeline.py --data-root D:/your_data/0_Raw_Images_Tiled
  python run_pipeline.py --data-root D:/your_data/0_Raw_Images_Tiled --stages filter,trace
  python run_pipeline.py --data-root D:/your_data/0_Raw_Images_Tiled --audit-only
  python run_pipeline.py --data-root D:/your_data/0_Raw_Images_Tiled --check-only
  python run_pipeline.py --scan-data D:/your_data/0_Raw_Images_Tiled

注意: source_md5 按源图绝对路径计算，--data-root 必须与生成历史产物时一致，
否则旧 task/结果会被视为另一张图。
"""

import argparse
import csv
import importlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.join(PROJECT_ROOT, "pline")

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_PREFLIGHT = 3
EXIT_STAGE = 4
EXIT_AUDIT = 5
EXIT_INTERRUPT = 130

STAGE_MODULES = {
    "plan": "1_plan_tiles",
    "infer": "2_infer_stomata",
    "filter": "3_filter_noise",
    "trace": "4_trace_lineage",
    "boundary": "5_fit_boundary",
}


def _term(level, msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sys.stdout.buffer.write(("%s,000 [%s] %s\n" % (ts, level, msg)).encode("utf-8"))
    sys.stdout.flush()


def build_parser():
    p = argparse.ArgumentParser(
        description="气孔检测后处理管线一键入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="source_md5 按源图绝对路径计算，--data-root 必须与历史产物一致。",
    )
    p.add_argument("--data-root", help="数据路径 (推荐直接填 0_Raw_Images_Tiled；默认取 pline/config.py 的 DEFAULT_DATA_PATH)")
    p.add_argument("--raw-dir", help="原始 TIFF 根 (默认 <data-root>/0_Raw_Images_Tiled)")
    p.add_argument("--scan-data", nargs="?", const="", metavar="PATH",
                   help="只扫描数据目录结构并退出；PATH 可为数据根 / 0_Raw_Images_Tiled / 其子目录")
    p.add_argument("--result-root", help="结果根 (默认 <仓库根>/pline_result)")
    p.add_argument("--stages", help="逗号分隔的阶段，默认全部；支持 all")
    p.add_argument("--skip-infer", action="store_true", help="跳过推理阶段")
    p.add_argument("--force", default="", help="强制重算 filter/boundary，支持 all")
    p.add_argument("--continue-on-error", action="store_true", help="阶段失败后继续执行下游")
    p.add_argument("--check-only", action="store_true", help="只做启动自检")
    p.add_argument("--audit-only", action="store_true", help="不跑阶段，只做结果驱动对账")
    p.add_argument("--dry-run", action="store_true", help="打印解析结果后退出")
    p.add_argument("--require-gpu", action="store_true", help="无 CUDA 视为致命")
    p.add_argument("--require-data", action="store_true", help="check-only 时数据缺失也视为致命")
    p.add_argument("--require-all-sources", action="store_true",
                   help="RAW 中有源图未产出最终结果也判失败")
    p.add_argument("--no-keep-awake", action="store_true", help="透传给推理脚本")
    return p


def _parse_stages(value, parser):
    if value is None:
        return list(STAGE_ORDER)
    if value.strip().lower() == "all":
        return list(STAGE_ORDER)
    items = [x.strip().lower() for x in value.split(",") if x.strip()]
    unknown = [x for x in items if x not in STAGE_ORDER]
    if unknown:
        parser.error("未知阶段: %s (可选: %s)" % (", ".join(unknown), ", ".join(STAGE_ORDER)))
    return [s for s in STAGE_ORDER if s in items]


def _parse_force(value):
    items = [x.strip().lower() for x in (value or "").split(",") if x.strip()]
    if "all" in items:
        return {"filter", "boundary"}, []
    known = {"filter", "boundary"}
    accepted = {x for x in items if x in known}
    ignored = [x for x in items if x not in known]
    return accepted, ignored


def _import_stage(name):
    module_name = "pline." + STAGE_MODULES[name]
    mod = importlib.import_module(module_name)
    mod_dir = os.path.dirname(os.path.abspath(mod.__file__))
    if os.path.normcase(mod_dir) != os.path.normcase(PIPELINE_DIR):
        raise RuntimeError("阶段模块来自 %s，期望 %s" % (mod_dir, PIPELINE_DIR))
    return mod


def _run_plan(settings, pn):
    mod = _import_stage("plan")
    planner = mod.VSITaskPlanner(
        tile_size=settings["plan_params"]["tile_size"],
        overlap_ratio=settings["plan_params"]["overlap_ratio"],
        research_root=pn.RESEARCH_ROOT,
    )
    planner.plan(pn.RAW_DIR, pn.TASKS_DIR)
    return {}


def _run_infer(settings, args):
    cmd = [sys.executable, "-u", os.path.join(PIPELINE_DIR, "2_infer_stomata.py")]
    if args.no_keep_awake:
        cmd.append("--no-keep-awake")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(cmd, cwd=PIPELINE_DIR, env=env, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise RuntimeError("推理脚本退出码 %d" % proc.returncode)
    return {"returncode": proc.returncode}


def _run_filter(settings, force):
    mod = _import_stage("filter")
    return mod.main(settings["filter_params"], force_filter=("filter" in force)) or {}


def _run_trace(settings):
    mod = _import_stage("trace")
    return mod.main() or {}


def _run_boundary(settings, force):
    mod = _import_stage("boundary")
    return mod.main(settings["boundary_params"], force=("boundary" in force)) or {}


def _execute_stage(name, settings, args, force, pn):
    if name == "plan":
        return _run_plan(settings, pn)
    if name == "infer":
        return _run_infer(settings, args)
    if name == "filter":
        return _run_filter(settings, force)
    if name == "trace":
        return _run_trace(settings)
    if name == "boundary":
        return _run_boundary(settings, force)
    raise RuntimeError("未知阶段: %s" % name)


# ---------------------------------------------------------------------------
# 结果驱动溯源
# ---------------------------------------------------------------------------

def _normalize_path(path):
    if not path:
        return ""
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _same_path(a, b):
    return bool(a) and bool(b) and _normalize_path(a) == _normalize_path(b)


def _dedup(items):
    seen = set()
    out = []
    for x in items:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _md5_from_filtered_name(name, pn):
    return pn.extract_filtered_md5(name)


def _md5_from_boundary_name(name, pn):
    if not name.endswith("_mc.json"):
        return None
    return pn.extract_filtered_md5(name[:-len("_mc.json")] + ".parquet")


def _md5_from_inference_name(name):
    stem = os.path.splitext(name)[0]
    m = re.search(r"_([0-9a-fA-F]{8})$", stem)
    return m.group(1).lower() if m else None


def _parquet_rows(path):
    try:
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).metadata.num_rows
    except Exception:
        try:
            import pandas as pd
            return len(pd.read_parquet(path, columns=["abs_x"]))
        except Exception:
            return None


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _check_md5_chain(md5, pn):
    """md5 → task JSON / inference parquet / 源 TIFF。"""
    issues = []
    task_path = None
    inference_path = None
    source = ""
    tiffs = []

    if not md5:
        issues.append("BAD_NAME")
    else:
        task_cands = pn.find_task_jsons_by_md5(md5)
        if len(task_cands) == 1:
            task_path = task_cands[0]
        elif len(task_cands) == 0:
            issues.append("MISSING_TASK")
        else:
            issues.append("DUPLICATE_TASK")

        inf_cands = pn.find_inference_parquets_by_md5(md5)
        if len(inf_cands) == 1:
            inference_path = inf_cands[0]
        elif len(inf_cands) == 0:
            issues.append("MISSING_INFERENCE")
        else:
            issues.append("DUPLICATE_INFERENCE")

    if task_path:
        try:
            meta = pn.get_task_meta(task_path)
            source = meta.get("source_path", "") or ""
        except Exception:
            issues.append("READ_TASK_FAILED")
        if source:
            tiffs = pn.find_source_tiffs(source)
            if len(tiffs) == 0:
                issues.append("MISSING_TIFF")
            elif len(tiffs) > 1:
                issues.append("AMBIGUOUS_TIFF")
        else:
            issues.append("MISSING_SOURCE_PATH")

    return {
        "md5": md5,
        "task": task_path,
        "inference": inference_path,
        "source": source,
        "tiff": tiffs[0] if len(tiffs) == 1 else "",
        "issues": _dedup(issues),
    }


def _check_task_artifact(path, pn):
    issues = []
    source = ""
    tiff = ""
    try:
        data = _load_json(path)
        if not data.get("tasks"):
            issues.append("EMPTY_TASKS")
        meta = data.get("metadata") or {}
        source = meta.get("source_path", "") or ""
        if not source:
            issues.append("MISSING_SOURCE_PATH")
        else:
            tiffs = pn.find_source_tiffs(source)
            if len(tiffs) == 0:
                issues.append("MISSING_TIFF")
            elif len(tiffs) > 1:
                issues.append("AMBIGUOUS_TIFF")
            else:
                tiff = tiffs[0]
    except Exception:
        issues.append("READ_TASK_FAILED")
    return {
        "artifact": os.path.basename(path),
        "kind": "task",
        "issues": _dedup(issues),
        "source": source,
        "tiff": tiff,
    }


def _check_inference_artifact(path, pn):
    md5 = _md5_from_inference_name(os.path.basename(path))
    chain = _check_md5_chain(md5, pn)
    issues = list(chain["issues"])
    if chain["task"] and chain["inference"]:
        try:
            data = _load_json(chain["task"])
            detected = data.get("detected_count")
            rows = _parquet_rows(chain["inference"])
            if detected is not None and rows is not None and rows != detected:
                issues.append("ROW_MISMATCH")
        except Exception:
            issues.append("READ_TASK_FAILED")
    return {
        "artifact": os.path.basename(path),
        "kind": "inference",
        "issues": _dedup(issues),
        "source": chain["source"],
        "tiff": chain["tiff"],
    }


def _read_trace_report(pn):
    path = os.path.join(pn.FILTERED_DIR, "A_Trace_Report.csv")
    rows = {}
    if not os.path.isfile(path):
        return rows, path
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                name = row.get("filtered") or ""
                if name:
                    rows[name] = row
    except Exception:
        pass
    return rows, path


def _check_filtered_artifact(path, pn, trace_rows):
    name = os.path.basename(path)
    md5 = _md5_from_filtered_name(name, pn)
    chain = _check_md5_chain(md5, pn)
    issues = list(chain["issues"])
    row = trace_rows.get(name)
    if row and row.get("status") == "FAIL":
        issues.append("TRACE_FAIL")
        notes = row.get("notes", "")
        issues.extend([x.strip() for x in notes.split(",") if x.strip()])
    return {
        "artifact": name,
        "kind": "filtered",
        "issues": _dedup(issues),
        "source": chain["source"],
        "tiff": chain["tiff"],
    }


def _check_boundary_artifact(path, pn, trace_rows):
    name = os.path.basename(path)
    md5 = _md5_from_boundary_name(name, pn)
    chain = _check_md5_chain(md5, pn)
    issues = list(chain["issues"])

    filtered_name = name[:-len("_mc.json")] + ".parquet"
    filtered_path = os.path.join(pn.FILTERED_DIR, filtered_name)
    if not os.path.isfile(filtered_path):
        issues.append("MISSING_FILTERED")
    else:
        row = trace_rows.get(filtered_name)
        if row and row.get("status") == "FAIL":
            issues.append("TRACE_FAIL")
            issues.extend([x.strip() for x in row.get("notes", "").split(",") if x.strip()])

    boundary_source = ""
    try:
        bdata = _load_json(path)
        boundary_source = bdata.get("source", "") or ""
    except Exception:
        issues.append("READ_BOUNDARY_FAILED")
    if boundary_source and chain["source"] and not _same_path(boundary_source, chain["source"]):
        issues.append("SOURCE_MISMATCH")

    return {
        "artifact": name,
        "kind": "boundary",
        "issues": _dedup(issues),
        "source": chain["source"] or boundary_source,
        "tiff": chain["tiff"],
    }


def _list_boundary_jsons(pn):
    if not os.path.isdir(pn.BOUNDARY_DIR):
        return []
    return sorted(
        os.path.join(pn.BOUNDARY_DIR, f)
        for f in os.listdir(pn.BOUNDARY_DIR)
        if f.startswith("Filtered_") and f.endswith("_mc.json")
    )


def _list_filtered_parquets(pn):
    if not os.path.isdir(pn.FILTERED_DIR):
        return []
    return sorted(
        os.path.join(pn.FILTERED_DIR, f)
        for f in os.listdir(pn.FILTERED_DIR)
        if f.startswith("Filtered_") and f.endswith(".parquet")
    )


def _list_inference_parquets(pn):
    out = []
    if not os.path.isdir(pn.INFERENCE_DIR):
        return out
    for root, _, files in os.walk(pn.INFERENCE_DIR):
        for f in files:
            if f.startswith("task_") and f.endswith(".parquet"):
                out.append(os.path.join(root, f))
    return sorted(out)


def _list_task_jsons(pn):
    out = []
    if not os.path.isdir(pn.TASKS_DIR):
        return out
    for root, _, files in os.walk(pn.TASKS_DIR):
        if "Error_Samples" in root.split(os.sep):
            continue
        for f in files:
            if f.startswith("task_") and f.endswith(".json"):
                out.append(os.path.join(root, f))
    return sorted(out)


def _select_final_artifacts(stages, pn, audit_only):
    """按阶段选择最终产物；audit_only 时允许降级到现有产物。"""
    if "boundary" in stages:
        files = _list_boundary_jsons(pn)
        if files or not audit_only:
            return "boundary", files
    if "filter" in stages or "trace" in stages or ("boundary" in stages and audit_only):
        files = _list_filtered_parquets(pn)
        if files or not audit_only:
            return "filtered", files
    if "infer" in stages or ("filter" in stages and audit_only):
        files = _list_inference_parquets(pn)
        if files or not audit_only:
            return "inference", files
    if "plan" in stages or audit_only:
        return "task", _list_task_jsons(pn)
    return "none", []


def _collect_known_sources(pn):
    """RAW 图像；RAW 不在时退回 task JSON 的 source_path。"""
    sources = []
    if pn.RAW_DIR and os.path.isdir(pn.RAW_DIR):
        for root, _, files in os.walk(pn.RAW_DIR):
            for f in files:
                if f.lower().endswith(tuple(getattr(pn, "IMAGE_EXTS", (".vsi", ".tif", ".tiff")))):
                    sources.append(os.path.join(root, f))
    if not sources:
        for task in _list_task_jsons(pn):
            try:
                sp = pn.get_task_meta(task).get("source_path", "")
            except Exception:
                sp = ""
            if sp:
                sources.append(sp)
    return sorted(set(sources))


def _check_artifact(path, kind, pn, trace_rows):
    if kind == "boundary":
        return _check_boundary_artifact(path, pn, trace_rows)
    if kind == "filtered":
        return _check_filtered_artifact(path, pn, trace_rows)
    if kind == "inference":
        return _check_inference_artifact(path, pn)
    return _check_task_artifact(path, pn)


def run_postflight(settings, pn, stages, trace_stats, require_all_sources, audit_only, logger=None):
    kind, artifacts = _select_final_artifacts(stages, pn, audit_only)
    trace_rows, trace_report = _read_trace_report(pn)

    results = [_check_artifact(path, kind, pn, trace_rows) for path in artifacts]
    failed = [r for r in results if r["issues"]]
    ok_count = len(results) - len(failed)

    covered = set()
    for r in results:
        if r.get("source"):
            covered.add(_normalize_path(r["source"]))

    known = _collect_known_sources(pn)
    unprocessed = [p for p in known if _normalize_path(p) not in covered]

    trace_fail = int((trace_stats or {}).get("fail", 0) or 0)
    trace_total = int((trace_stats or {}).get("total", 0) or 0)
    if trace_rows and (not trace_stats or not trace_total):
        # 4 号脚本未返回统计时，以报告 CSV 为准
        statuses = [row.get("status") for row in trace_rows.values()]
        trace_total = len(statuses)
        trace_fail = statuses.count("FAIL")
        trace_stats = {
            "total": trace_total,
            "ok": statuses.count("OK"),
            "warn": statuses.count("WARN"),
            "fail": trace_fail,
            "source": "A_Trace_Report.csv",
        }

    audit_issues = []
    if not artifacts:
        audit_issues.append("NO_FINAL_ARTIFACTS")
    if failed:
        audit_issues.append("BROKEN_CHAIN:%d" % len(failed))
    if trace_fail:
        audit_issues.append("TRACE_FAIL:%d" % trace_fail)
    if require_all_sources and unprocessed:
        audit_issues.append("UNPROCESSED_SOURCES:%d" % len(unprocessed))

    audit_ok = not audit_issues

    pn.term("INFO", "==== 后置对账（结果驱动） ====")
    pn.term("INFO", "最终产物: %s %d 个 | 链路完整 %d | 缺失 %d"
            % (kind, len(artifacts), ok_count, len(failed)))
    for r in results:
        if r["issues"]:
            pn.term("WARNING", "  FAIL %s: %s" % (r["artifact"], ", ".join(r["issues"])))
        elif logger:
            logger.info("  OK   %s -> %s" % (r["artifact"], r.get("source", "")))

    pn.term("INFO", "未产出最终结果的源图: %d 张 (仅信息)" % len(unprocessed))
    for p in unprocessed[:20]:
        pn.term("INFO", "  - %s" % os.path.basename(p))
    if len(unprocessed) > 20:
        pn.term("INFO", "  ... 其余 %d 张见 postflight JSON" % (len(unprocessed) - 20))
    if require_all_sources and unprocessed:
        pn.term("ERROR", "  --require-all-sources: %d 张源图无最终结果" % len(unprocessed))

    if trace_stats:
        pn.term("INFO", "溯源对账: total=%s ok=%s warn=%s fail=%s%s"
                % (trace_stats.get("total"), trace_stats.get("ok"),
                   trace_stats.get("warn"), trace_stats.get("fail"),
                   "" if trace_report and os.path.isfile(trace_report) else " (无报告文件)"))
    if audit_issues:
        pn.term("WARNING", "对账结论: FAIL (%s)" % ", ".join(audit_issues))
    else:
        pn.term("INFO", "对账结论: OK")

    summary = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pipeline_dir": settings["pipeline_dir"],
        "data_root": settings["data_root"],
        "raw_dir": settings["raw_dir"],
        "result_root": settings["result_root"],
        "stages": list(stages),
        "final_kind": kind,
        "final_artifacts": artifacts,
        "results": results,
        "artifact_total": len(artifacts),
        "artifact_ok": ok_count,
        "artifact_failed": len(failed),
        "trace": trace_stats or {},
        "trace_report": trace_report,
        "unprocessed_sources": unprocessed,
        "require_all_sources": require_all_sources,
        "audit_issues": audit_issues,
        "audit_ok": audit_ok,
    }

    if os.path.isdir(settings["result_root"]):
        try:
            logs_dir = os.path.join(settings["result_root"], "logs")
            os.makedirs(logs_dir, exist_ok=True)
            out_path = os.path.join(
                logs_dir, "postflight_%s.json" % datetime.now().strftime("%Y%m%d_%H%M%S")
            )
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            pn.term("INFO", "对账明细: %s" % out_path)
            summary["report"] = out_path
        except Exception as e:
            pn.term("WARNING", "对账明细写入失败: %s" % e)

    return audit_ok, summary


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

STAGE_ORDER = ("plan", "infer", "filter", "trace", "boundary")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    stages = _parse_stages(args.stages, parser)
    if args.skip_infer:
        explicit = args.stages is not None
        if explicit and "infer" in stages:
            parser.error("--skip-infer 与显式 --stages 中的 infer 冲突")
        stages = [s for s in stages if s != "infer"]
    if not stages:
        parser.error("没有选中任何阶段")

    force, ignored_force = _parse_force(args.force)
    for name in ignored_force:
        _term("WARNING", "--force %s 不支持，已忽略 (仅 filter/boundary 生效)" % name)

    sys.path.insert(0, PROJECT_ROOT)
    try:
        from pline import config as cfg
    except Exception as e:
        _term("ERROR", "无法导入 pline.config: %s" % e)
        return EXIT_USAGE

    # 只扫描目录结构，不加载其余配置、不执行阶段
    if args.scan_data is not None:
        from pline import scan_data
        scan_path = (args.scan_data or args.data_root
                     or os.environ.get("PLINE_DATA_ROOT") or cfg.DEFAULT_DATA_PATH)
        if not scan_path:
            _term("ERROR", "--scan-data 需要路径，或先填写 pline/config.py 的 DEFAULT_DATA_PATH")
            return EXIT_USAGE
        return scan_data.scan_and_print(scan_path)

    try:
        settings = cfg.load_settings(args)
    except cfg.ConfigError as e:
        _term("ERROR", str(e))
        return EXIT_PREFLIGHT
    cfg.apply_env(settings)

    try:
        from pline import pipeline_naming as pn
        from pline import preflight
    except Exception as e:
        _term("ERROR", "无法导入管线模块: %s" % e)
        return EXIT_USAGE

    pn_dir = os.path.dirname(os.path.abspath(pn.__file__))
    if os.path.normcase(pn_dir) != os.path.normcase(PIPELINE_DIR):
        _term("ERROR", "管线模块解析错误: %s (期望 %s)" % (pn_dir, PIPELINE_DIR))
        return EXIT_PREFLIGHT

    _term("INFO", "==== pipeline ====")
    _term("INFO", "[入口] 管线目录: %s" % PIPELINE_DIR)
    _term("INFO", "[入口] 数据根:   %s" % settings["data_root"])
    _term("INFO", "[入口] 原始目录: %s" % settings["raw_dir"])
    _term("INFO", "[入口] 结果目录: %s" % settings["result_root"])
    _term("INFO", "[入口] 阶段: %s | force=%s | continue_on_error=%s"
          % (",".join(stages), ",".join(sorted(force)) or "none", args.continue_on_error))
    _term("INFO", "[配置] filter=%s stage5=%s"
          % (cfg.filter_hash(settings["filter_params"])[:16],
             cfg.boundary_hash(settings["boundary_params"])[:16]))

    if args.dry_run:
        return EXIT_OK

    preflight_stages = ["trace"] if args.audit_only else stages
    report = preflight.run_preflight(
        settings, preflight_stages,
        check_only=args.check_only or args.audit_only,
        require_data=args.require_data,
        require_gpu=args.require_gpu,
    )
    _term("INFO", "==== 启动自检 ====")
    for line in report.render():
        _term("INFO", line)

    if report.fatal_count:
        _term("ERROR", "启动自检失败 (%d 项)，未执行任何阶段" % report.fatal_count)
        return EXIT_PREFLIGHT

    if args.check_only:
        _term("INFO", "check-only 完成")
        return EXIT_OK

    pn.ensure_dirs()
    logger = pn.setup_run_log(
        "pipeline",
        data_root=settings["data_root"],
        raw_dir=settings["raw_dir"],
        result_root=settings["result_root"],
        stages=",".join(stages),
        force=",".join(sorted(force)) or "none",
        filter_hash=cfg.filter_hash(settings["filter_params"]),
        stage5_hash=cfg.boundary_hash(settings["boundary_params"]),
    )

    stage_results = {}
    any_failed = False
    upstream_failed = False
    t_start = time.time()

    if args.audit_only:
        _term("INFO", "==== audit-only: 跳过阶段执行 ====")
    else:
        for name in stages:
            if upstream_failed and not args.continue_on_error:
                stage_results[name] = {
                    "status": "skipped_upstream", "stats": {}, "error": "上游阶段失败",
                }
                _term("WARNING", "[%s] 跳过（上游阶段失败）" % name)
                logger.warning("[%s] 跳过（上游阶段失败）" % name)
                continue
            _term("INFO", "[%s] 开始" % name)
            logger.info("[%s] 开始" % name)
            t0 = time.time()
            try:
                stats = _execute_stage(name, settings, args, force, pn)
                elapsed = time.time() - t0
                stage_results[name] = {"status": "ok", "stats": stats or {}, "error": None}
                _term("INFO", "[%s] 完成 (%.1fs)" % (name, elapsed))
                logger.info("[%s] 完成 (%.1fs) %s" % (name, elapsed, stats or ""))
            except KeyboardInterrupt:
                _term("WARNING", "用户中断")
                logger.warning("用户中断")
                return EXIT_INTERRUPT
            except Exception as e:
                elapsed = time.time() - t0
                any_failed = True
                upstream_failed = True
                stage_results[name] = {
                    "status": "failed", "stats": {}, "error": "%s: %s" % (type(e).__name__, e),
                }
                _term("ERROR", "[%s] 失败: %s" % (name, e))
                logger.error("[%s] 失败 (%.1fs): %s" % (name, elapsed, e), exc_info=True)

    # 后置对账：trace 未跑时补跑一次；跑过则直接读它写的报告（4 号可能不返回统计）
    trace_result = stage_results.get("trace")
    if trace_result is None:
        try:
            trace_stats = _run_trace(settings) or {}
        except Exception as e:
            _term("WARNING", "对账前补跑 trace 失败: %s" % e)
            trace_stats = {"total": 0, "ok": 0, "warn": 0, "fail": 1, "error": str(e)}
    else:
        trace_stats = trace_result.get("stats") or {}

    audit_ok, audit_summary = run_postflight(
        settings, pn, stages, trace_stats,
        require_all_sources=args.require_all_sources,
        audit_only=args.audit_only,
        logger=logger,
    )

    elapsed = time.time() - t_start
    _term("INFO", "==== 完成 | 耗时 %.1fs ====" % elapsed)
    for name in stages:
        r = stage_results.get(name)
        if r is None:
            _term("INFO", "  %-8s audit-only" % name)
        else:
            _term("INFO", "  %-8s %s%s"
                  % (name, r["status"], (" (%s)" % r["error"]) if r.get("error") else ""))

    if any_failed:
        return EXIT_STAGE
    if not audit_ok:
        return EXIT_AUDIT
    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        _term("WARNING", "用户中断")
        sys.exit(EXIT_INTERRUPT)
