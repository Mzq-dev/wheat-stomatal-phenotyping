# -*- coding: utf-8 -*-
"""
preflight.py — 一键运行前的启动自检
====================================
全局性问题 (路径/依赖/模型/插件/输出可写) 直接判 fatal，入口据此在阶段 1
之前停止；单样本或历史产物问题只记 warning。

顶层只依赖标准库；pyvips/cv2/torch 等按所选阶段懒加载。
"""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

try:
    from . import config as cfg
except ImportError:
    import config as cfg


@dataclass
class Check:
    name: str
    level: str  # ok | warn | fatal
    message: str


@dataclass
class PreflightReport:
    checks: list = field(default_factory=list)

    @property
    def fatal_count(self):
        return sum(1 for c in self.checks if c.level == "fatal")

    @property
    def warn_count(self):
        return sum(1 for c in self.checks if c.level == "warn")

    def add(self, name, level, message):
        self.checks.append(Check(name, level, message))

    def render(self):
        lines = []
        icons = {"ok": "  [ok]  ", "warn": "  [warn]", "fatal": "  [FATAL]"}
        for c in self.checks:
            lines.append("%s %-22s %s" % (icons.get(c.level, "  [?]   "), c.name, c.message))
        lines.append(
            "  自检汇总: fatal=%d, warn=%d" % (self.fatal_count, self.warn_count)
        )
        return lines


def _emit(line):
    sys.stdout.buffer.write((line + "\n").encode("utf-8"))
    sys.stdout.flush()


def _nearest_existing(path):
    p = os.path.abspath(path)
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return p


def _check_writable(path):
    """用临时文件探测路径是否可写，返回 (ok, error)。"""
    target = _nearest_existing(path)
    if not target or not os.path.isdir(target):
        return False, "找不到可用的父目录: %s" % path
    # 盘根目录不做 mkstemp（Windows 下可能触发权限/系统目录问题），只做 access 判断
    norm = os.path.normpath(target)
    if os.path.dirname(norm) == norm:
        ok = os.access(target, os.W_OK)
        return ok, "" if ok else "盘根目录不可写: %s" % target
    try:
        fd, tmp = tempfile.mkstemp(prefix=".pline_preflight_", dir=target)
        os.close(fd)
        os.remove(tmp)
        return True, ""
    except Exception as e:
        return False, str(e)


def _iter_images(raw_dir):
    found = []
    if not raw_dir or not os.path.isdir(raw_dir):
        return found
    for root, _, files in os.walk(raw_dir):
        for f in files:
            if f.lower().endswith(cfg.IMAGE_EXTS):
                found.append(os.path.join(root, f))
    return sorted(found)


def _find_task_jsons(tasks_dir):
    found = []
    if not os.path.isdir(tasks_dir):
        return found
    for root, _, files in os.walk(tasks_dir):
        if "Error_Samples" in root.split(os.sep):
            continue
        for f in files:
            if f.startswith("task_") and f.endswith(".json"):
                found.append(os.path.join(root, f))
    return sorted(found)


def _find_parquets(directory):
    found = []
    if not os.path.isdir(directory):
        return found
    for root, _, files in os.walk(directory):
        for f in files:
            if f.endswith(".parquet") and not f.startswith("A_"):
                found.append(os.path.join(root, f))
    return sorted(found)


def _check_dependencies(report, stages):
    required = set()
    if "plan" in stages:
        required.add("pyvips")
    if "infer" in stages:
        required.update(["torch", "ultralytics", "pyvips", "pandas", "pyarrow", "numpy", "tqdm"])
    if "filter" in stages:
        required.update(["numpy", "pandas", "torch", "torchvision", "sklearn",
                         "scipy", "matplotlib", "tqdm"])
    if "trace" in stages:
        required.update(["pandas", "pyarrow"])
    if "boundary" in stages:
        required.update(["numpy", "pandas", "cv2", "pyvips", "torch",
                         "scipy", "matplotlib", "tqdm"])

    missing = []
    for name in sorted(required):
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(name)
        except Exception:
            missing.append(name)
    if missing:
        report.add("依赖", "fatal", "缺少模块: %s" % ", ".join(missing))
    else:
        report.add("依赖", "ok", "所选阶段的依赖均存在 (%d 个)" % len(required))

    # 原生库问题无法靠 find_spec 发现，这里只轻量导入 pyvips/cv2
    for name in ("pyvips", "cv2"):
        if name not in required:
            continue
        try:
            __import__(name)
            report.add("%s 导入" % name, "ok", "可正常导入")
        except Exception as e:
            report.add("%s 导入" % name, "fatal", "%s: %s" % (type(e).__name__, e))


def _check_gpu(report, stages, require_gpu):
    if "infer" not in stages:
        return
    code = "import torch; print(1 if torch.cuda.is_available() else 0)"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=120,
        )
        available = proc.returncode == 0 and proc.stdout.strip().endswith("1")
    except Exception as e:
        report.add("GPU", "warn", "无法检测 CUDA (%s)，推理将走 CPU" % e)
        return
    if available:
        report.add("GPU", "ok", "CUDA 可用")
    elif require_gpu:
        report.add("GPU", "fatal", "CUDA 不可用 (--require-gpu)")
    else:
        report.add("GPU", "warn", "CUDA 不可用，推理将走 CPU (可加 --require-gpu 设为致命)")


def _check_infer_env(report, settings, stages):
    if "infer" not in stages:
        return
    pipeline_dir = settings["pipeline_dir"]
    plugin_dir = os.environ.get("PROTO_PLUGIN_DIR") or os.path.join(pipeline_dir, "vendor")
    plugin_file = os.path.join(plugin_dir, "attention_modules.py")
    if not os.path.isfile(plugin_file):
        report.add("推理插件", "fatal", "找不到 attention_modules.py: %s" % plugin_file)
    else:
        try:
            with open(plugin_file, "r", encoding="utf-8", errors="ignore") as f:
                has_class = "ProtoHighRes" in f.read()
            report.add("推理插件", "ok" if has_class else "warn",
                       plugin_file + ("" if has_class else " (未找到 ProtoHighRes 字样)"))
        except Exception as e:
            report.add("推理插件", "warn", "无法读取 %s: %s" % (plugin_file, e))

    model = settings["infer_params"]["model_path"]
    if not os.path.isfile(model):
        report.add("模型权重", "fatal", "找不到模型文件: %s" % model)
    elif os.path.getsize(model) < 1024 * 1024:
        report.add("模型权重", "fatal", "模型文件过小 (%d bytes): %s" % (os.path.getsize(model), model))
    else:
        report.add("模型权重", "ok", "%s (%.1f MB)" % (model, os.path.getsize(model) / 1024 / 1024))


def _check_tiff_sample(report, raw_images, check_only, require_data):
    if not raw_images:
        return
    try:
        import pyvips
    except Exception:
        return  # 依赖检查已报 fatal
    sample = raw_images[:3]
    ok = 0
    failures = []
    for path in sample:
        try:
            img = pyvips.Image.new_from_file(path, page=0, access="random")
            if img.width > 0 and img.height > 0:
                ok += 1
            else:
                failures.append(os.path.basename(path))
            del img
        except Exception as e:
            failures.append("%s (%s)" % (os.path.basename(path), e))
    if ok == 0:
        level = "warn" if (check_only and not require_data) else "fatal"
        report.add("抽样TIFF", level, "抽样的 %d 张 TIFF 全部无法读取" % len(sample))
    elif failures:
        report.add("抽样TIFF", "warn", "%d/%d 张无法读取: %s" % (len(failures), len(sample), "; ".join(failures[:3])))
    else:
        report.add("抽样TIFF", "ok", "%d 张抽样可正常读取" % ok)


def _check_task_jsons(report, task_jsons, stages, check_only, require_data):
    if not task_jsons:
        # 只跑 plan 时为空是正常的；任何需要下游输入的情况都应报错
        needed = bool(stages) and ("plan" not in stages)
        level = "fatal" if needed else "warn"
        if check_only and not require_data:
            level = "warn"
        report.add("任务JSON", level, "未找到任何 task JSON")
        return

    import json
    corrupted = []
    missing_source = []
    sources = {}
    for path in task_jsons:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            sp = (data.get("metadata") or {}).get("source_path") or ""
            if not sp:
                missing_source.append(os.path.basename(path))
            else:
                sources.setdefault(os.path.normcase(os.path.abspath(sp)), []).append(path)
        except Exception as e:
            corrupted.append("%s (%s)" % (os.path.basename(path), e))

    if corrupted:
        level = "fatal" if len(corrupted) == len(task_jsons) else "warn"
        report.add("任务JSON", level, "%d/%d 个损坏: %s" % (len(corrupted), len(task_jsons), "; ".join(corrupted[:3])))
    else:
        report.add("任务JSON", "ok", "%d 个可读" % len(task_jsons))
    if missing_source:
        report.add("任务JSON来源", "warn", "%d 个缺少 metadata.source_path" % len(missing_source))
    dups = {k: v for k, v in sources.items() if len(v) > 1}
    if dups:
        report.add("任务JSON重复", "warn", "%d 个 source_path 对应多个 task JSON" % len(dups))


def _check_unmatched(report, pn):
    inference = _find_parquets(pn.INFERENCE_DIR)
    missing_task = []
    for path in inference:
        base = os.path.splitext(os.path.basename(path))[0]
        if pn.find_task_json_from_parquet(base) is None:
            missing_task.append(os.path.basename(path))
    if missing_task:
        report.add("未配对推理", "warn", "%d 个 inference parquet 找不到 task JSON: %s"
                   % (len(missing_task), ", ".join(missing_task[:3])))
    else:
        report.add("未配对推理", "ok", "inference 均可配对到 task JSON")

    error_samples = 0
    if os.path.isdir(pn.TASKS_DIR):
        for root, _, files in os.walk(pn.TASKS_DIR):
            if "Error_Samples" in root.split(os.sep):
                error_samples += sum(1 for f in files if f.endswith(".json"))
    if error_samples:
        report.add("Error_Samples", "warn", "%d 个任务在 Error_Samples 中" % error_samples)


def _check_stage_inputs(report, pn, stages, check_only, require_data):
    def level_for_missing():
        if check_only and not require_data:
            return "warn"
        return "fatal"

    if "plan" not in stages and "infer" in stages:
        if not _find_task_jsons(pn.TASKS_DIR):
            report.add("阶段输入", level_for_missing(), "选中 infer 但没有 task JSON")
    if "infer" not in stages and "filter" in stages:
        if not _find_parquets(pn.INFERENCE_DIR):
            report.add("阶段输入", level_for_missing(), "选中 filter 但没有 inference parquet")
    if "filter" not in stages and "trace" in stages:
        if not _find_parquets(pn.FILTERED_DIR):
            report.add("阶段输入", level_for_missing(), "选中 trace 但没有 filtered parquet")
    if "filter" not in stages and "boundary" in stages:
        if not _find_parquets(pn.FILTERED_DIR):
            report.add("阶段输入", level_for_missing(), "选中 boundary 但没有 filtered parquet")


def run_preflight(settings, stages, check_only=False, require_data=False, require_gpu=False):
    report = PreflightReport()
    stages = tuple(stages)

    try:
        from . import pipeline_naming as pn
    except ImportError:
        import pipeline_naming as pn

    # --- 模块身份 ---
    pn_dir = os.path.dirname(os.path.abspath(pn.__file__))
    if os.path.normcase(pn_dir) != os.path.normcase(settings["pipeline_dir"]):
        report.add("模块身份", "fatal", "pipeline_naming 来自 %s，期望 %s"
                   % (pn_dir, settings["pipeline_dir"]))
    else:
        report.add("模块身份", "ok", "管线目录: %s" % pn_dir)

    result_root = os.path.normcase(os.path.abspath(settings["result_root"]))
    if result_root.startswith(os.path.normcase(os.path.abspath(settings["pipeline_dir"]) + os.sep)):
        report.add("结果目录", "fatal", "结果根不能位于 pline/ 内: %s" % settings["result_root"])
    else:
        report.add("结果目录", "ok", settings["result_root"])

    # --- 路径与数据 ---
    raw_dir = settings["raw_dir"]
    data_level = "warn" if (check_only and not require_data) else "fatal"
    if not raw_dir:
        report.add("原始目录", "fatal", "RAW_DIR 为空")
    elif not os.path.isdir(raw_dir):
        report.add("原始目录", data_level, "RAW_DIR 不存在: %s" % raw_dir)
    else:
        report.add("原始目录", "ok", raw_dir)

    raw_images = _iter_images(raw_dir)
    if "plan" in stages:
        if not raw_images:
            report.add("RAW内容", data_level, "RAW_DIR 下没有 .vsi/.tif/.tiff")
        else:
            report.add("RAW内容", "ok", "%d 张源图" % len(raw_images))
            _check_tiff_sample(report, raw_images, check_only, require_data)

    # --- 输出可写 + 磁盘 ---
    ok, err = _check_writable(settings["result_root"])
    report.add("输出可写", "ok" if ok else "fatal",
               settings["result_root"] if ok else "不可写: %s" % err)
    for sub in ("tasks", "inference", "filtered", "boundary", "manifests", "logs", "temp"):
        path = os.path.join(settings["result_root"], sub)
        if os.path.isdir(path):
            sub_ok, sub_err = _check_writable(path)
            if not sub_ok:
                report.add("输出子目录", "fatal", "%s 不可写: %s" % (path, sub_err))
    try:
        usage = shutil.disk_usage(_nearest_existing(settings["result_root"]))
        free_gb = usage.free / (1024 ** 3)
        level = "fatal" if free_gb < 1 else ("warn" if free_gb < 5 else "ok")
        report.add("磁盘空间", level, "可用 %.1f GB" % free_gb)
    except Exception as e:
        report.add("磁盘空间", "warn", "无法检测: %s" % e)

    # --- 依赖 / 推理环境 ---
    _check_dependencies(report, stages)
    _check_gpu(report, stages, require_gpu)
    _check_infer_env(report, settings, stages)

    # --- 配置 ---
    param_errors = []
    param_errors += cfg.validate_params("plan", settings["plan_params"])
    param_errors += cfg.validate_params("infer", settings["infer_params"])
    param_errors += cfg.validate_params("filter", settings["filter_params"])
    param_errors += cfg.validate_params("boundary", settings["boundary_params"])
    param_errors += cfg.validate_physics(settings["filter_params"], settings["boundary_params"])
    if param_errors:
        report.add("参数", "fatal", "; ".join(param_errors))
    else:
        report.add("参数", "ok", "filter=%s stage5=%s"
                   % (cfg.filter_hash(settings["filter_params"])[:16],
                      cfg.boundary_hash(settings["boundary_params"])[:16]))

    # --- 已有任务与阶段输入 ---
    task_jsons = _find_task_jsons(pn.TASKS_DIR)
    _check_task_jsons(report, task_jsons, stages, check_only, require_data)
    _check_stage_inputs(report, pn, stages, check_only, require_data)
    _check_unmatched(report, pn)

    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="管线启动自检")
    parser.add_argument("--data-root")
    parser.add_argument("--raw-dir")
    parser.add_argument("--result-root")
    parser.add_argument("--stages", default="all")
    parser.add_argument("--require-data", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args(argv)

    if args.stages.strip().lower() == "all":
        stages = list(cfg.ALL_STAGES)
    else:
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        unknown = [s for s in stages if s not in cfg.ALL_STAGES]
        if unknown:
            parser.error("未知阶段: %s" % ", ".join(unknown))

    try:
        settings = cfg.load_settings(args)
    except cfg.ConfigError as e:
        _emit("[FATAL] %s" % e)
        return 3
    cfg.apply_env(settings)

    report = run_preflight(settings, stages, check_only=True,
                           require_data=args.require_data,
                           require_gpu=args.require_gpu)
    _emit("==== preflight ====")
    for line in report.render():
        _emit(line)
    return 3 if report.fatal_count else 0


if __name__ == "__main__":
    sys.exit(main())
