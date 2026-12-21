# -*- coding: utf-8 -*-
"""
pipeline_naming.py — 命名体系 + 路径解析 + 状态账本
====================================================
命名链: 源TIFF → task JSON → 推理parquet → 过滤parquet → 边界产物
每级通过 MD5 前8位 + 源图简称 唯一标识一图一源。

路径来自 PLINE_DATA_ROOT / PLINE_RAW_DIR / PLINE_RESULT_ROOT 环境变量，
由入口 run_pipeline.py 在首次 import 之前写入；独立运行脚本时可自行设置。
"""

import os, re, json, hashlib, logging
from datetime import datetime

_PLINE_DIR    = os.path.dirname(os.path.abspath(__file__))

RESEARCH_ROOT = os.environ.get("PLINE_DATA_ROOT", "")
RAW_DIR       = os.environ.get("PLINE_RAW_DIR") or (
    os.path.join(RESEARCH_ROOT, "0_Raw_Images_Tiled") if RESEARCH_ROOT else ""
)

# 管线所有产出集中在 pline_result/ 下
_RESULT_ROOT  = os.environ.get("PLINE_RESULT_ROOT") or os.path.join(
    os.path.dirname(_PLINE_DIR), "pline_result")
TASKS_DIR     = os.path.join(_RESULT_ROOT, "tasks")
INFERENCE_DIR = os.path.join(_RESULT_ROOT, "inference")
FILTERED_DIR  = os.path.join(_RESULT_ROOT, "filtered")
BOUNDARY_DIR  = os.path.join(_RESULT_ROOT, "boundary")
MANIFEST_DIR  = os.path.join(_RESULT_ROOT, "manifests")
LOG_DIR       = os.path.join(_RESULT_ROOT, "logs")
TEMP_DIR      = os.path.join(_RESULT_ROOT, "temp")

# ==============================================================================
# 1. 核心命名函数 — 全链路统一
# ==============================================================================

def source_md5(source_path):
    """源图路径 → MD5 前8位 (稳定标识, 不依赖文件夹名)"""
    return hashlib.md5(source_path.replace('\\','/').encode()).hexdigest()[:8]

def source_shortname(source_path):
    """源图路径 → 安全简称 (去掉扩展名, 替换特殊字符)"""
    basename = os.path.splitext(os.path.basename(source_path))[0]
    return re.sub(r'[^\w-]', '_', basename)[:40]

def planner_json_name(source_path):
    """源图路径 → task JSON 文件名: task_{shortname}_{md5}.json"""
    return f"task_{source_shortname(source_path)}_{source_md5(source_path)}.json"

def filtered_parquet_name(source_path):
    """源图路径 → 过滤后parquet名: Filtered_{md5}_{shortname}.parquet"""
    return f"Filtered_{source_md5(source_path)}_{source_shortname(source_path)}.parquet"

def boundary_json_name(source_path):
    """源图路径 → 边界JSON名: Filtered_{md5}_{shortname}_mc.json"""
    return f"Filtered_{source_md5(source_path)}_{source_shortname(source_path)}_mc.json"

def mc_viz_name(source_path):
    """源图路径 → MC渲染图名: Filtered_{md5}_{shortname}_mc.jpg"""
    return f"Filtered_{source_md5(source_path)}_{source_shortname(source_path)}_mc.jpg"

# ==============================================================================
# 2. 反查/溯源函数 — 沿链路上溯下行
# ==============================================================================

def find_task_json_for_source(source_path):
    """源图路径 → 找到对应的 task JSON 路径"""
    name = planner_json_name(source_path)
    for root, _, files in os.walk(TASKS_DIR):
        if 'Error_Samples' in root.split(os.sep): continue
        if name in files: return os.path.join(root, name)
    return None

def find_task_json_from_parquet(parquet_basename):
    """parquet文件名(无后缀) → task JSON 路径 (精确匹配)"""
    jname = parquet_basename + '.json'
    for root, _, files in os.walk(TASKS_DIR):
        if 'Error_Samples' in root.split(os.sep): continue
        if jname in files: return os.path.join(root, jname)
    return None

def find_task_json_from_tile_id(tile_id):
    """从 tile_id (如 Shot_791_r009_c003) → task JSON (模糊匹配)"""
    bn = re.sub(r'_r\d{3}_c\d{3}$', '', tile_id)
    for root, _, files in os.walk(TASKS_DIR):
        if 'Error_Samples' in root.split(os.sep): continue
        for f in files:
            if f.endswith('.json') and bn in f:
                return os.path.join(root, f)
    return None

def find_task_json_for_filtered(filtered_basename):
    """过滤后parquet文件名 → task JSON (通过读tile_id列反查)"""
    fp = os.path.join(FILTERED_DIR, filtered_basename)
    try:
        import pandas as pd
        df = pd.read_parquet(fp, columns=['tile_id'])
        for tid in df['tile_id'].unique():
            jp = find_task_json_from_tile_id(tid)
            if jp: return jp
    except: pass
    return None

def find_source_tiff(source_path):
    """source_path → TIFF实际位置 (先找原路径, 再在RAW_DIR下搜)"""
    if os.path.exists(source_path): return source_path
    bn = os.path.basename(source_path)
    for root, _, files in os.walk(RAW_DIR):
        if bn in files: return os.path.join(root, bn)
    return None

def find_original_parquet(task_basename):
    """task JSON basename (无后缀) → infer_stomata.py产出的原始parquet (边界限定, 防子串误匹配)"""
    marker = f"task_{task_basename}_"
    for root, _, files in os.walk(INFERENCE_DIR):
        for f in files:
            if f.endswith('.parquet') and marker in f:
                return os.path.join(root, f)
    return None

def extract_filtered_md5(filename):
    """Filtered_{md5}_{shortname}.parquet → 8位md5; 不符合命名返回 None"""
    stem = os.path.splitext(os.path.basename(filename))[0]
    parts = stem.split('_')
    if len(parts) >= 2 and parts[0] == 'Filtered' and re.fullmatch(r'[0-9a-fA-F]{8}', parts[1]):
        return parts[1].lower()
    return None

def find_task_jsons_by_md5(md5):
    """按文件名后缀 _{md5}.json 精确查找 task JSON, 返回列表 (用于检测 0/1/多个)"""
    suffix = f"_{md5}.json"
    out = []
    for root, _, files in os.walk(TASKS_DIR):
        if 'Error_Samples' in root.split(os.sep): continue
        for f in files:
            if f.startswith('task_') and f.endswith(suffix):
                out.append(os.path.join(root, f))
    return out

def find_inference_parquets_by_md5(md5):
    """按文件名后缀 _{md5}.parquet 精确查找 inference parquet, 返回列表"""
    suffix = f"_{md5}.parquet"
    out = []
    for root, _, files in os.walk(INFERENCE_DIR):
        for f in files:
            if f.endswith(suffix):
                out.append(os.path.join(root, f))
    return out

def find_source_tiffs(source_path):
    """source_path 存在则返回自身; 否则返回 RAW_DIR 下同名文件的全部匹配项"""
    if not source_path:
        return []
    if os.path.exists(source_path):
        return [source_path]
    bn = os.path.basename(source_path)
    out = []
    for root, _, files in os.walk(RAW_DIR):
        if bn in files:
            out.append(os.path.join(root, bn))
    return out

def get_task_meta(task_json_path):
    """读task JSON → 返回 metadata dict"""
    with open(task_json_path, 'r', encoding='utf-8') as f:
        return json.load(f).get("metadata", {})

# ==============================================================================
# 3. 公共工具
# ==============================================================================

def term(level, msg):
    """统一终端输出 (带时间戳)"""
    import sys
    from datetime import datetime
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    sys.stdout.buffer.write(f"{ts},000 [{level}] {msg}\n".encode('utf-8'))
    sys.stdout.flush()

def ensure_dirs():
    for d in [_RESULT_ROOT, TASKS_DIR, INFERENCE_DIR, FILTERED_DIR, BOUNDARY_DIR,
              os.path.join(BOUNDARY_DIR, "_viz"), MANIFEST_DIR, LOG_DIR, TEMP_DIR]:
        os.makedirs(d, exist_ok=True)

# ==============================================================================
# 4. 目录+汇总CSV名 — 避免脚本间互相覆盖
# ==============================================================================

FILTER_SUMMARY_CSV = os.path.join(FILTERED_DIR, "A_Filter_Summary.csv")
MC_SUMMARY_CSV     = os.path.join(BOUNDARY_DIR, "A_MC_Summary.csv")
CONTENT_REGISTRY   = os.path.join(MANIFEST_DIR, "_content_registry.json")

def compute_content_md5(filepath):
    """计算整个文件的 MD5 (内容哈希, 非路径哈希)。逐块读取, 大文件友好。"""
    h = hashlib.md5()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):  # 1MB 块
            h.update(chunk)
    return h.hexdigest()

def manifest_path(source_path):
    """源图路径 → manifest JSON 路径"""
    return os.path.join(MANIFEST_DIR, f"manifest_{source_md5(source_path)}.json")

def init_manifest(source_path):
    """读取已有 manifest; 不存在时才创建空白 manifest。"""
    try:
        existing = read_manifest(source_path)
        if existing is not None:
            return existing
    except Exception:
        pass
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    m = {
        "source_path": source_path,
        "source_md5": source_md5(source_path),
        "created_at": now,
        "updated_at": now,
        "steps": {
            "plan":     {"status": "pending", "time": None, "output": None},
            "infer":    {"status": "pending", "time": None, "output": None, "detection_count": None},
            "filter":   {"status": "pending", "time": None, "output": None, "before": None, "after": None, "config": {}},
            "trace":    {"status": "pending", "time": None},
            "boundary": {"status": "pending", "time": None, "output": None, "rendered": False, "area_mm2": None, "render_error": None},
        }
    }
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    _write_manifest(m)
    return m

def read_manifest(source_path):
    """读取 manifest, 不存在返回 None"""
    mp = manifest_path(source_path)
    if not os.path.exists(mp): return None
    with open(mp, 'r', encoding='utf-8') as f:
        return json.load(f)

def update_manifest(source_path, step_name, data):
    """更新某一步的状态并写盘。data 为 dict, 合并到 steps[step_name]"""
    m = read_manifest(source_path)
    if m is None: m = init_manifest(source_path)
    m["steps"][step_name].update(data)
    m["steps"][step_name]["time"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    m["updated_at"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    _write_manifest(m)
    return m

def manifest_status(source_path):
    """读 manifest 返回可读的单行状态字符串"""
    m = read_manifest(source_path)
    if m is None: return "NO_MANIFEST"
    parts = []
    for step in ["plan","infer","filter","trace","boundary"]:
        s = m["steps"].get(step, {})
        st = s.get("status","?")
        icon = {"done":"[ok]","pending":"[...]","skipped":"[~]","failed":"[FAIL]"}.get(st, "?")
        parts.append(f"{step}:{icon}")
    return " | ".join(parts)

def _write_manifest(m):
    mp = manifest_path(m["source_path"])
    with open(mp, 'w', encoding='utf-8') as f:
        json.dump(m, f, indent=2, ensure_ascii=False)

# ==============================================================================
# 6. 运行日志 — 结构化文件日志 + 事后对账
# ==============================================================================

_g_run_logger = None  # 模块级单例，确保一次运行只有一个日志文件

def setup_run_log(script_name, **config):
    """创建运行日志文件，返回 logger。一次运行只创建一次文件。
       config 为关键字参数，自动写入日志头部作为配置快照。"""
    global _g_run_logger
    os.makedirs(LOG_DIR, exist_ok=True)

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(LOG_DIR, f"{script_name}_{ts}.log")

    logger = logging.getLogger(f"pipeline.{script_name}.{ts}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # 防御清理
    for h in logger.handlers[:]:
        h.close(); logger.removeHandler(h)

    fh = logging.FileHandler(log_path, encoding='utf-8', delay=False)
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)-7s] %(message)s'))
    logger.addHandler(fh)

    # 配置快照
    logger.info("=" * 60)
    logger.info(f"RUN: {script_name}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"LOG:  {log_path}")
    logger.info("-" * 60)
    for k, v in config.items():
        logger.info(f"  {k} = {v}")
    logger.info("=" * 60)

    _g_run_logger = logger
    return logger

def get_logger():
    """返回当前 run logger，未初始化返回 None"""
    return _g_run_logger

def verify_source(source_path):
    """对账单张源图：读 manifest → 逐步骤检查文件存在 + 行数匹配。
       返回 (ok: bool, detail: str)。"""
    m = read_manifest(source_path)
    if m is None:
        return False, f"{os.path.basename(source_path)}: NO_MANIFEST"

    name = os.path.basename(source_path)
    parts = [name]
    all_ok = True

    for step, check in [
        ("plan",     lambda s: _check_exists(s.get("output"))),
        ("infer",    lambda s: _check_parquet(s.get("output"), s.get("detection_count"))),
        ("filter",   lambda s: _check_parquet(s.get("output"), s.get("after"))),
        ("trace",    lambda s: (True, "")),  # trace 无文件产出
        ("boundary", lambda s: _check_boundary(s)),
    ]:
        s = m["steps"].get(step, {})
        status = s.get("status", "pending")
        if status != "done":
            parts.append(f"{step}:pending")
            continue
        ok, note = check(s)
        if ok:
            if step == "boundary":
                rendered = s.get("rendered", False)
                icon = "rendered" if rendered else ("no_render:" + (s.get("render_error","?")[:20]))
                parts.append(f"{step}:[ok]({icon})")
            elif step == "filter":
                parts.append(f"{step}:[ok]({s.get('after','?')})")
            elif step == "infer":
                parts.append(f"{step}:[ok]({s.get('detection_count','?')})")
            else:
                parts.append(f"{step}:[ok]")
        else:
            all_ok = False
            parts.append(f"{step}:[FAIL]({note})")

    return all_ok, "  ".join(parts)

def verify_all_sources(source_paths):
    """对账全部源图，返回汇总行列表"""
    lines = []
    ok_count = fail_count = 0
    for sp in source_paths:
        ok, detail = verify_source(sp)
        if ok: ok_count += 1
        else: fail_count += 1
        lines.append(detail)
    lines.append(f"--- 对账: {ok_count} 完整, {fail_count} 异常 ---")
    return lines

# ---- 内部检查函数 ----

def _check_exists(path):
    if path and os.path.exists(path): return True, ""
    return False, f"file_missing:{path or 'None'}"

def _check_parquet(path, expected_rows):
    if not path or not os.path.exists(path):
        return False, f"file_missing:{path or 'None'}"
    if expected_rows is None:
        return True, ""
    try:
        import pandas as pd
        actual = len(pd.read_parquet(path, columns=['abs_x']))
        if actual == expected_rows:
            return True, ""
        return False, f"row_mismatch:expected={expected_rows} actual={actual}"
    except Exception as e:
        return False, f"read_error:{e}"

def _check_boundary(s):
    json_path = s.get("output")
    if not json_path or not os.path.exists(json_path):
        return False, f"json_missing:{json_path or 'None'}"
    rendered = s.get("rendered", False)
    if not rendered:
        err = s.get("render_error", "unknown")
        return True, f"render_skipped:{err}"  # 不阻断，渲染不是必须
    return True, ""

# ==============================================================================
# 7. 内容注册表 — 基于文件内容哈希的身份溯源
# ==============================================================================

_CONTENT_REGISTRY_CACHE = None

def _read_content_registry():
    """读取内容注册表，失败返回空 dict"""
    global _CONTENT_REGISTRY_CACHE
    if _CONTENT_REGISTRY_CACHE is not None:
        return _CONTENT_REGISTRY_CACHE
    if not os.path.exists(CONTENT_REGISTRY):
        return {"entries": {}}
    try:
        with open(CONTENT_REGISTRY, 'r', encoding='utf-8') as f:
            _CONTENT_REGISTRY_CACHE = json.load(f)
    except Exception:
        _CONTENT_REGISTRY_CACHE = {"entries": {}}
    return _CONTENT_REGISTRY_CACHE

def _write_content_registry(data):
    """原子写入内容注册表"""
    global _CONTENT_REGISTRY_CACHE
    data["last_updated"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    tmp = CONTENT_REGISTRY + ".tmp"
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, CONTENT_REGISTRY)
        _CONTENT_REGISTRY_CACHE = data
    except Exception:
        pass

def register_source_content(filepath, logger=None):
    """计算 TIFF 内容哈希, 注册到内容注册表, 检测冲突。

    返回: (content_md5: str, is_new: bool, conflicts: list)
      content_md5: 文件内容 MD5 (32 位十六进制)
      is_new: 首次注册为 True, 已存在为 False
      conflicts: 冲突条目列表 [(path, first_seen), ...], 同一内容在不同路径时非空
    """
    filepath = filepath.replace('\\', '/')
    content_md5 = compute_content_md5(filepath)
    size_mb = round(os.path.getsize(filepath) / (1024 * 1024), 1)

    registry = _read_content_registry()
    entries = registry.setdefault("entries", {})

    entry = entries.get(content_md5)
    if entry is None:
        # 首次注册
        entries[content_md5] = {
            "paths": [filepath],
            "first_seen": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "file_size_mb": size_mb,
        }
        _write_content_registry(registry)
        if logger:
            logger.info(f"[内容注册] 新图片: {content_md5} ({size_mb}MB) → {os.path.basename(filepath)}")
        return content_md5, True, []

    # 已存在
    is_new = filepath not in entry["paths"]
    if is_new:
        entry["paths"].append(filepath)
        _write_content_registry(registry)

    conflicts = [(p, entry["first_seen"]) for p in entry["paths"] if p != filepath]
    if conflicts and logger:
        for cp, first in conflicts:
            logger.warning(f"[内容注册] ⚠ 重复图片! {os.path.basename(filepath)} 与 {os.path.basename(cp)} 内容相同 ({content_md5}), 首次注册于 {first}")

    return content_md5, is_new, conflicts
