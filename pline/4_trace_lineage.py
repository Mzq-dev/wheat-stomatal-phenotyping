# -*- coding: utf-8 -*-
"""
4_trace_lineage.py — 溯源对账 (只读, 不改数据)
=============================================
命名/放置约定:
  filtered/Filtered_{md5}_{shortname}.parquet
    → tasks/**/task_{shortname}_{md5}.json
    → inference/**/task_{shortname}_{md5}.parquet
    → RAW_DIR 下的源 TIFF

以 filtered 文件名中的 8 位 md5 为主键精确反查, 不依赖 shortname 唯一。
校验:
  - filtered 文件名可解析出 md5;
  - task JSON / inference parquet 各唯一;
  - 两者 basename 一致;
  - filtered 的 tile_id 是 task JSON 的子集;
  - 源 TIFF 唯一可定位。

输出:
  - 终端摘要 + logs/trace_*.log
  - filtered/A_Trace_Report.csv 逐文件明细
"""

import os, json, pandas as pd
try:
    from .pipeline_naming import (
        FILTERED_DIR,
        extract_filtered_md5, find_task_jsons_by_md5,
        find_inference_parquets_by_md5, find_source_tiffs,
        find_task_json_from_tile_id, find_original_parquet,
        get_task_meta, term, setup_run_log,
    )
except ImportError:
    from pipeline_naming import (
        FILTERED_DIR,
        extract_filtered_md5, find_task_jsons_by_md5,
        find_inference_parquets_by_md5, find_source_tiffs,
        find_task_json_from_tile_id, find_original_parquet,
        get_task_meta, term, setup_run_log,
    )

REPORT_COLUMNS = ["filtered", "md5", "task_json", "inference_parquet", "tiff", "source_path", "status", "notes"]


def _read_filtered_tile_ids(path):
    df = pd.read_parquet(path, columns=['tile_id'])
    return set(df['tile_id'].astype(str).unique())


def _read_task_data(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    logger = setup_run_log("trace")
    term("INFO", "==== trace_lineage 溯源对账 ====")
    if not os.path.exists(FILTERED_DIR):
        logger.error(f"目录不存在: {FILTERED_DIR}")
        term("WARNING", f"目录不存在: {FILTERED_DIR}")
        return

    filtered_files = [f for f in os.listdir(FILTERED_DIR)
                      if f.endswith('.parquet') and not f.startswith('A_')]
    if not filtered_files:
        logger.warning("无过滤后parquet文件")
        term("WARNING", "无过滤后parquet文件")
    logger.info(f"[扫描] {len(filtered_files)} 个过滤后parquet")
    term("INFO", f"[扫描] {len(filtered_files)} 个过滤后parquet")

    report = []
    status_counts = {"OK": 0, "WARN": 0, "FAIL": 0}
    issue_counts = {}

    for ff in sorted(filtered_files):
        fp = os.path.join(FILTERED_DIR, ff)
        md5 = extract_filtered_md5(ff)
        issues = []
        task_json = None
        inference_parquet = None
        tiff = None
        source_path = ""

        if not md5:
            issues.append("BAD_FILTERED_NAME")

        try:
            filtered_tids = _read_filtered_tile_ids(fp)
        except Exception as e:
            filtered_tids = set()
            issues.append("READ_FILTERED_FAILED")
            logger.warning(f"[读取失败] {ff}: {e}")

        # 1) task JSON: 按 md5 精确查找; 找不到再回退旧的 tile_id 反查
        if md5:
            cands = find_task_jsons_by_md5(md5)
            if len(cands) == 1:
                task_json = cands[0]
            elif len(cands) > 1:
                issues.append("DUPLICATE_TASK")
            else:
                if filtered_tids:
                    task_json = find_task_json_from_tile_id(sorted(filtered_tids)[0])
                if task_json:
                    issues.append("FALLBACK_TASK")
                else:
                    issues.append("MISSING_TASK")

        # 2) inference parquet: 按 md5 精确查找; 找不到再回退
        if md5:
            cands = find_inference_parquets_by_md5(md5)
            if len(cands) == 1:
                inference_parquet = cands[0]
            elif len(cands) > 1:
                issues.append("DUPLICATE_INFERENCE")
            else:
                if task_json:
                    task_base = os.path.splitext(os.path.basename(task_json))[0]
                    inference_parquet = find_original_parquet(task_base)
                if inference_parquet:
                    issues.append("FALLBACK_INFERENCE")
                else:
                    issues.append("MISSING_INFERENCE")

        # 3) task JSON 与 inference parquet 的 basename 必须一致
        if task_json and inference_parquet:
            task_base = os.path.splitext(os.path.basename(task_json))[0]
            inf_base = os.path.splitext(os.path.basename(inference_parquet))[0]
            if task_base != inf_base:
                issues.append("NAME_MISMATCH")

        # 4) filtered 的 tile_id 必须是 task JSON 的子集
        if task_json and filtered_tids:
            try:
                task_data = _read_task_data(task_json)
                task_tids = {t.get("task_id") for t in task_data.get("tasks", []) if t.get("task_id")}
                if task_tids and not filtered_tids.issubset(task_tids):
                    issues.append("TILE_MISMATCH")
            except Exception:
                issues.append("READ_TASK_FAILED")

        # 5) 源 TIFF 唯一可定位
        if task_json:
            try:
                meta = get_task_meta(task_json)
                source_path = meta.get("source_path", "") or ""
            except Exception:
                issues.append("READ_TASK_META_FAILED")

        if source_path:
            candidates = find_source_tiffs(source_path)
            if len(candidates) == 1:
                tiff = candidates[0]
            elif len(candidates) > 1:
                issues.append("AMBIGUOUS_TIFF")
            else:
                issues.append("MISSING_TIFF")
        elif task_json:
            issues.append("MISSING_SOURCE_PATH")

        # 6) 状态: 回退只是 WARN; 其他问题一律 FAIL
        fatal = [x for x in issues if x not in ("FALLBACK_TASK", "FALLBACK_INFERENCE")]
        if fatal:
            status = "FAIL"
        elif issues:
            status = "WARN"
        else:
            status = "OK"

        status_counts[status] += 1
        for x in issues:
            issue_counts[x] = issue_counts.get(x, 0) + 1

        row = {
            "filtered": ff,
            "md5": md5 or "",
            "task_json": task_json or "",
            "inference_parquet": inference_parquet or "",
            "tiff": tiff or "",
            "source_path": source_path,
            "status": status,
            "notes": ",".join(issues),
        }
        report.append(row)

        line = (f"[{status}] {ff} | md5={md5 or '-'} | "
                f"task={'Y' if task_json else 'N'} | inf={'Y' if inference_parquet else 'N'} | "
                f"tiff={'Y' if tiff else 'N'} | {','.join(issues) if issues else '完整可溯源'}")
        (logger.info if status == "OK" else logger.warning)(line)
        term("INFO", f"  {line}")
        if status != "OK":
            logger.warning(f"    task={task_json or '-'} | inf={inference_parquet or '-'} | tiff={tiff or '-'}")

    report_path = os.path.join(FILTERED_DIR, "A_Trace_Report.csv")
    try:
        pd.DataFrame(report, columns=REPORT_COLUMNS).to_csv(
            report_path, index=False, encoding="utf-8-sig"
        )
        logger.info(f"[报告] {report_path}")
        term("INFO", f"[报告] {report_path}")
    except Exception as e:
        logger.warning(f"[报告] 写入失败: {e}")
        term("WARNING", f"[报告] 写入失败: {e}")

    total = len(report)
    logger.info("=" * 60)
    logger.info(f"[溯源结果] {total} 过滤parquet | OK:{status_counts['OK']} "
                f"WARN:{status_counts['WARN']} FAIL:{status_counts['FAIL']}")
    for k in sorted(issue_counts):
        logger.info(f"  {k}: {issue_counts[k]}")
    term("INFO", f"[溯源结果] {total} 个 | OK:{status_counts['OK']} "
                 f"WARN:{status_counts['WARN']} FAIL:{status_counts['FAIL']}")
    if issue_counts:
        term("INFO", "  问题: " + " | ".join(f"{k}:{v}" for k, v in sorted(issue_counts.items())))


if __name__ == "__main__":
    main()
