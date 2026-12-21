# -*- coding: utf-8 -*-
import os
import glob
import atexit
import ctypes

# =================================================================
# 1. 资源压制策略 (针对 8GB 显存机型的稳定性配置)
# =================================================================
# 强制 libvips 使用单线程，防止在多核 CPU 上因并发裁剪大图导致内存 (RAM) 溢出
os.environ['VIPS_CONCURRENCY'] = '1'
# 限制 VIPS 缓存为 500MB，确保绝大部分物理内存留给 PyTorch 和 YOLO 推理引擎
os.environ['VIPS_CACHE_MAX'] = '500M'

# HighRes Proto 模型加载需要 attention_modules.py 中的 ProtoHighRes 类定义。
# 该文件是模型 pickle 的运行时依赖, 必须保持 "attention_modules" 这个模块名;
# 默认随管线放在 vendor/ 下, 也可用 PROTO_PLUGIN_DIR 指向外部目录。
import sys as _sys
_VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
_PROTO_PLUGIN_DIR = os.environ.get("PROTO_PLUGIN_DIR", _VENDOR_DIR)
_PROTO_PLUGIN_FILE = os.path.join(_PROTO_PLUGIN_DIR, "attention_modules.py")
if not os.path.exists(_PROTO_PLUGIN_FILE):
    raise RuntimeError(
        "找不到 attention_modules.py（模型加载必需）: "
        f"{_PROTO_PLUGIN_FILE}\n"
        "请恢复 pline/vendor/attention_modules.py，或设置 PROTO_PLUGIN_DIR 指向包含该文件的目录。"
    )
_sys.path.insert(0, _PROTO_PLUGIN_DIR)

import json
import hashlib # 用于数据完整性 MD5 校验
import numpy as np

import pyvips
import logging
import torch
import shutil
import gc
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
import time # 用于处理锁的时间戳和原子化替换
import traceback # 用于异常时输出完整调用栈
from ultralytics import YOLO
from tqdm import tqdm
from datetime import datetime


class MD5MismatchError(ValueError):
    """源图当前 MD5 与 task JSON 中记录的不一致。"""


class SourceMissingError(FileNotFoundError):
    """task JSON 指向的源图不存在。"""


def _load_task_json(json_path):
    """读取 task JSON, 区分结构性损坏与暂时性 I/O 失败。

    返回 (data, error_kind, error):
      error_kind = None             读取成功
                 = "invalid_json"   解析失败, 应隔离
                 = "unreadable"     暂时无法读取, 本次跳过
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f), None, None
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return None, "invalid_json", e
    except OSError as e:
        return None, "unreadable", e


def _file_md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_infer_config(model_path, conf_threshold, plugin_path):
    """计算影响推理结果的配置指纹。

    只包含会改变检出结果的项：模型文件、conf、attention_modules。
    batch_size 只影响显存和速度，不纳入 hash，避免改 batch 触发全量重算。
    """
    model_md5 = _file_md5(model_path) if os.path.exists(model_path) else "missing"
    plugin_md5 = _file_md5(plugin_path) if os.path.exists(plugin_path) else "missing"
    cfg = {
        "conf_threshold": float(conf_threshold),
        "model_md5": model_md5,
        "plugin_md5": plugin_md5,
    }
    cfg_hash = hashlib.md5(
        json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return cfg, cfg_hash


class KeepAwake:
    """阻止 Windows 因空闲自动进入睡眠。

    只使用 ES_SYSTEM_REQUIRED，不请求保持屏幕常亮，因此息屏仍然正常。
    不能阻止：
      - 合盖睡眠（取决于合盖动作设置）
      - 手动点击睡眠 / 关机
      - Windows 更新强制重启
      - 断电、蓝屏、驱动崩溃
      - 某些 Modern Standby 配置下的低功耗待机

    该请求是线程级的；线程或进程退出后自动释放，不修改系统电源计划。
    """

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __init__(self, enabled=True, log=None):
        self.enabled = enabled and os.name == 'nt'
        self.active = False
        self.log = log or (lambda level, msg: print(f"[{level}] {msg}"))

    def enable(self):
        if not self.enabled or self.active:
            return
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(
                self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED
            )
            self.active = True
            self.log("INFO", "[电源] 已请求系统保持唤醒（仅阻止空闲睡眠；屏幕可关闭）")
        except Exception as e:
            self.active = False
            self.log("WARNING", f"[电源] 保持唤醒失败，将继续运行: {e}")

    def disable(self):
        if not self.active:
            return
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
            self.log("INFO", "[电源] 已恢复系统休眠策略")
        except Exception:
            pass
        finally:
            self.active = False

    def __enter__(self):
        self.enable()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.disable()
        return False


class VSITaskWorker:
    """
    【VSI 全视野切片自动化推理执行员】
    专门针对 RTX 4060 (8GB) 优化的工业级流水线。
    核心功能：Batch 推理、实时显存监控、全图坐标回溯、分布式冲突处理。
    """
    def __init__(self, model_path, batch_size=4, max_retries=3, conf_threshold=0.25):
        # --- 性能甜点位配置 ---
        self.batch_size = batch_size  # 4张/批次，是 8GB 显存处理 800px 切片的最佳平衡点

        # --- 工业级重试配置 ---
        self.max_retries = max_retries  # 最大重试次数，超过此限制将移入 Error_Samples
        # ---------------------

        # 检测置信度阈值
        self.conf_threshold = conf_threshold

        # 保存模型路径，避免 process_task 依赖 __main__ 块的全局变量
        self.model_path = model_path

        # 模型 pickle 依赖 attention_modules.ProtoHighRes, 启动时记录实际解析到的版本
        self.infer_config, self.infer_config_hash = compute_infer_config(
            os.path.abspath(model_path), self.conf_threshold, _PROTO_PLUGIN_FILE
        )
        self.model_md5 = self.infer_config["model_md5"]
        self.plugin_md5 = self.infer_config["plugin_md5"]
        self._term("INFO", f"[插件] attention_modules = {_PROTO_PLUGIN_FILE} (md5={self.plugin_md5[:12]})")
        self._term("INFO", f"[推理配置] conf={self.conf_threshold} model_md5={self.model_md5[:12]} "
                            f"plugin_md5={self.plugin_md5[:12]} hash={self.infer_config_hash[:16]}")

        # 初始化深度学习环境
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(model_path)  # 加载训练好的 YOLO11m-seg + HighRes Proto 模型
        
        # 管线输出全部在 pline_result/ 下
        try:
            from .pipeline_naming import (INFERENCE_DIR as _inf_dir, LOG_DIR as _log_dir,
                                          TEMP_DIR as _tmp_dir, RESEARCH_ROOT as _root,
                                          RAW_DIR as _raw_dir)
        except ImportError:
            from pipeline_naming import (INFERENCE_DIR as _inf_dir, LOG_DIR as _log_dir,
                                          TEMP_DIR as _tmp_dir, RESEARCH_ROOT as _root,
                                          RAW_DIR as _raw_dir)
        self.results_root = _inf_dir
        self.logs_root    = os.path.join(_log_dir, "infer")
        self.integrity_log_dir = os.path.join(_log_dir, "integrity")
        self.temp_dir     = _tmp_dir
        self._research_root = _root
        self.raw_dir = _raw_dir
        
        # 启动自清洗：删除上次运行可能残留的 PNG 碎图片文件
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
        
        # 自动化创建缺失的文件夹
        for d in [self.results_root, self.logs_root, self.temp_dir]:
            os.makedirs(d, exist_ok=True)
            
        # ===================== 【新增】模型预热，解决首次推理慢 =====================
        try:
            self.model.eval()
            with torch.no_grad():
                # 创建一张 dummy 空图用于预热（假设切片为 800x800）
                dummy_img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
                _ = self.model.predict(dummy_img, conf=self.conf_threshold, verbose=False)
        except Exception as e:
            # 预热失败不影响主程序启动，仅记录日志
            pass
        # ============================================================================

    def _term(self, level, msg):
        """向终端输出一行（带时间戳和级别）。文件日志由 task_logger 独立写入。"""
        import sys
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f"{ts},000 [{level}] {msg}\n"
        sys.stdout.buffer.write(line.encode('utf-8'))
        sys.stdout.flush()

    def get_gpu_mem(self):
        """利用 PyTorch 接口实时获取当前 GPU 已保留的显存 (MB)"""
        if torch.cuda.is_available():
            return torch.cuda.memory_reserved() / 1e6
        return 0

    def calculate_md5(self, file_path):
        """工业级数据完整性校验：计算大文件的 MD5 值"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def _setup_task_logger(self, log_path, file_id):
        """
        动态日志绑定：为当前的 JSON 任务单开启独立的监控记录。
        通过子记录器名隔离，彻底解决 0 KB 日志和句柄冲突问题。
        """
        # 1. 获取唯一的子记录器，避免干扰全局 root logger
        logger = logging.getLogger(file_id)
        logger.setLevel(logging.INFO)
        logger.propagate = False  # 禁止日志向上冒泡到 root，防止屏幕打印重复
        
        # 2. 清理可能存在的旧 Handler（防御性编程）
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
        
        # 3. 创建文件处理器，设置 delay=False 确保立即打开文件
        file_handler = logging.FileHandler(log_path, encoding='utf-8', delay=False)
        file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(file_handler)
        
        return logger, file_handler

    def archive_error_task(self, json_path, data, error_msg, task_logger=None, error_type="unknown"):
        """错误分类归档：将无法恢复的任务 JSON 移至 Error_Samples 文件夹"""
        error_samples_dir = os.path.join(os.path.dirname(json_path), "Error_Samples")
        os.makedirs(error_samples_dir, exist_ok=True)

        data["global_status"] = "failed"
        data["error_details"] = error_msg
        data["error_type"] = error_type
        data["failure_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 写入最终状态后移动
        temp_json = json_path + ".tmp"
        with open(temp_json, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(temp_json, json_path)

        target_path = os.path.join(error_samples_dir, os.path.basename(json_path))
        if os.path.exists(target_path):
            stem, ext = os.path.splitext(target_path)
            target_path = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}{ext}"
        try:
            shutil.move(json_path, target_path)
        except Exception as move_err:
            # move 失败：JSON 留在原位但已标记 failed，防止变成僵尸任务
            data["move_failed"] = True
            data["move_error"] = str(move_err)
            temp_json = json_path + ".tmp"
            with open(temp_json, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(temp_json, json_path)
            log_msg = f"[CRITICAL] 归档 move 失败，任务留在原位（状态=failed）: {json_path} → {str(move_err)}"
            if task_logger:
                task_logger.critical(log_msg)
            else:
                print(log_msg)
            return False

        log_msg = f"任务已归档至 Error_Samples: {target_path}"
        if task_logger:
            task_logger.critical(log_msg)
        else:
            print(log_msg)
        return True

    def quarantine_corrupt_json(self, json_path, task_logger=None, error=None):
        """把无法解析的 task JSON 原样移入 Error_Samples，不修改文件内容。"""
        error_samples_dir = os.path.join(os.path.dirname(json_path), "Error_Samples")
        os.makedirs(error_samples_dir, exist_ok=True)

        target_path = os.path.join(error_samples_dir, os.path.basename(json_path))
        if os.path.exists(target_path):
            stem, ext = os.path.splitext(target_path)
            target_path = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}{ext}"

        try:
            shutil.move(json_path, target_path)
        except Exception as move_err:
            log_msg = f"[CRITICAL] 坏 JSON 隔离失败，文件留在原位: {json_path} → {move_err}"
            if task_logger:
                task_logger.critical(log_msg)
            else:
                print(log_msg)
            return False

        try:
            with open(target_path + ".error.txt", 'w', encoding='utf-8') as f:
                f.write(f"quarantined_at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"original_path: {json_path}\n")
                f.write("error_type: invalid_json\n")
                f.write(f"error: {error}\n")
        except Exception:
            pass

        log_msg = f"坏 JSON 已隔离至 Error_Samples: {target_path}"
        if task_logger:
            task_logger.critical(log_msg)
        else:
            print(log_msg)
        return True

    @staticmethod
    def _close_task_logger(task_logger, f_handler):
        """在进入主 try 之前提前返回时，手动释放任务日志句柄。"""
        try:
            f_handler.flush()
            f_handler.close()
            task_logger.removeHandler(f_handler)
        except Exception:
            pass

    def process_task(self, json_path):
        """
        核心推理流水线：
        冲突检测 -> 完整性校验 -> 路径寻址 -> 批量裁剪 -> GPU 推理 -> 坐标映射还原 -> 原子化结果落地
        """
        sample_name = os.path.basename(os.path.dirname(json_path))
        sample_result_dir = os.path.join(self.results_root, sample_name)
        sample_log_dir = os.path.join(self.logs_root, sample_name)
        os.makedirs(sample_result_dir, exist_ok=True)
        os.makedirs(sample_log_dir, exist_ok=True)

        file_id = os.path.splitext(os.path.basename(json_path))[0]
        parquet_path = os.path.join(sample_result_dir, f"{file_id}.parquet")
        task_log_path = os.path.join(sample_log_dir, f"{file_id}.log")

        # 初始化独立日志对象
        task_logger, f_handler = self._setup_task_logger(task_log_path, file_id)
        t_start = time.time()
        task_logger.info(f">>> 启动推理: {file_id}")
        task_logger.info(f"[配置] batch_size={self.batch_size}, conf={self.conf_threshold}, max_retries={self.max_retries}")
        task_logger.info(f"[来源] JSON: {json_path}")
        f_handler.flush()

        # ===================== 清理上次崩溃可能残留的 .tmp 临时文件 =====================
        try:
            if os.path.exists(parquet_path + ".tmp"):
                os.remove(parquet_path + ".tmp")
                task_logger.warning("已清理上次残留的 .tmp 临时文件")
        except Exception:
            task_logger.warning("无法清理残留 .tmp 文件（可能被占用），将跳过清理继续推理")
        # ================================================================================

        # 预加载数据，用于后续可能的异常处理
        data, load_error_kind, load_error = _load_task_json(json_path)
        if load_error_kind == "invalid_json":
            task_logger.critical(f"task JSON 解析失败: {json_path}: {load_error}")
            moved = self.quarantine_corrupt_json(json_path, task_logger, load_error)
            self._term("ERROR", f"[坏JSON] {os.path.basename(json_path)}: {load_error} → "
                                f"{'已隔离' if moved else '隔离失败，文件保留'}")
            self._close_task_logger(task_logger, f_handler)
            return "invalid_json"
        if load_error_kind == "unreadable":
            task_logger.warning(f"task JSON 暂时无法读取，本次跳过: {json_path}: {load_error}")
            self._term("WARNING", f"[跳过] 无法读取 {os.path.basename(json_path)}: {load_error}")
            self._close_task_logger(task_logger, f_handler)
            return "unreadable_transient"

        parquet_writer = None  # 在 try 外声明，确保 finally 能访问
        vips_img = None         # 同上，防止 Windows 文件句柄泄漏
        try:
            # ===================== 【新增】JSON 任务单结构前置校验 =====================
            required_fields = ["metadata", "tasks"]
            for field in required_fields:
                if field not in data:
                    raise ValueError(f"JSON任务单缺少必填字段: {field}")
            required_meta_fields = ["source_path", "tile_config"]
            for field in required_meta_fields:
                if field not in data["metadata"]:
                    raise ValueError(f"JSON metadata缺少必填字段: {field}")
            # ============================================================================

            # ===================== 【修复1】结果文件丢失/损坏后重新推理 =====================
            if data.get("global_status") == "success":
                need_reprocess = False
                reason = ""
                
                # 检查1：文件是否存在
                if not os.path.exists(parquet_path):
                    need_reprocess = True
                    reason = "结果文件不存在"
                else:
                    # 检查2：文件大小是否 > 0（排除空文件）
                    if os.path.getsize(parquet_path) == 0:
                        need_reprocess = True
                        reason = "结果文件为空（可能损坏）"
                    else:
                        # 检查3：验证文件有效性（尝试读取）
                        try:
                            pd.read_parquet(parquet_path)
                        except Exception as e:
                            need_reprocess = True
                            reason = f"结果文件损坏，无法读取: {str(e)}"
                
                if not need_reprocess:
                    stored_hash = data.get("metadata", {}).get("infer_config_hash")
                    if stored_hash != self.infer_config_hash:
                        need_reprocess = True
                        reason = (f"推理配置变化或缺失 (记录={stored_hash or '无'}, "
                                  f"当前={self.infer_config_hash})")

                if need_reprocess:
                    task_logger.warning(f"⚠️ {reason}！将重新推理: {os.path.basename(parquet_path)}")
                    self._term("WARNING", f"[重算] {os.path.basename(json_path)}: {reason}")
                    data["global_status"] = "pending"  # 重置状态，强制重新推理
                    data.pop("finish_time", None)       # 清除旧的完成时间
                    data.pop("detected_count", None)    # 清除旧的检测数量
                    data.pop("failed_tiles", None)
                else:
                    task_logger.info("检测到该任务已标记为成功，且结果文件有效，config hash 一致，自动跳过。")
                    return "skipped_success"
            elif data.get("global_status") == "failed":
                # 如果任务已在 Error_Samples 下（归档成功）→ 正常跳过
                if "Error_Samples" in json_path.split(os.sep):
                    task_logger.info("任务已归档至 Error_Samples，跳过。")
                    return "skipped_failed"
                # 不在 Error_Samples → 上次 move 失败，重新尝试归档
                task_logger.warning("任务标记为 failed 但未归档，重新尝试移动...")
                self.archive_error_task(json_path, data, data.get("error_details", "未知错误"),
                                        task_logger, error_type=data.get("error_type", "unknown"))
                return "archived"
            # =========================================================================

            # ===================== 保存本次运行配置快照（仅在真正推理时写） =====================
            try:
                config_snapshot = {
                    "model_path": self.model_path,
                    "model_md5": self.model_md5,
                    "plugin_md5": self.plugin_md5,
                    "conf_threshold": self.conf_threshold,
                    "batch_size": self.batch_size,
                    "max_retries": self.max_retries,
                    "infer_config_hash": self.infer_config_hash,
                    "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                config_path = os.path.join(sample_result_dir, f"{file_id}_config.json")
                config_tmp = config_path + ".tmp"
                with open(config_tmp, 'w', encoding='utf-8') as f:
                    json.dump(config_snapshot, f, indent=2, ensure_ascii=False)
                os.replace(config_tmp, config_path)
            except Exception:
                pass
            # ============================================================================

            # 2. 自动路径寻址
            meta = data["metadata"]
            if self.raw_dir:
                potential_src = os.path.join(self.raw_dir, sample_name, os.path.basename(meta["source_path"]))
            else:
                potential_src = meta["source_path"]
            if os.path.exists(potential_src):
                src_path = potential_src
            else:
                task_logger.warning(f"Fallback 路径不存在: {potential_src}，使用 source_path")
                src_path = meta["source_path"]

            task_logger.info(f"[链路] JSON: {json_path}")
            task_logger.info(f"[链路] TIFF: {src_path}")
            task_logger.info(f"[链路] 输出: {parquet_path}")

            # --- 2.1 数据完整性校验 (MD5 验证) ---
            if not os.path.exists(src_path):
                raise SourceMissingError(f"原始 TIF 文件不存在: {src_path}")

            task_logger.info(f"[校验] 正在进行 MD5: {os.path.basename(src_path)}")
            f_handler.flush()
            actual_md5 = self.calculate_md5(src_path)
            
            if "expected_md5" in meta:
                if actual_md5 != meta["expected_md5"]:
                    raise MD5MismatchError(f"MD5 校验失败！预期: {meta['expected_md5']}, 实际: {actual_md5}")
                task_logger.info(f"[校验] MD5 一致，文件完整")
            else:
                data["metadata"]["expected_md5"] = actual_md5
                task_logger.info(f"[校验] 首次记录 MD5: {actual_md5[:16]}...")
                # 立即持久化 MD5，防止后续 OOM 崩溃导致 MD5 丢失
                try:
                    temp_json_md5 = json_path + ".md5_tmp"
                    with open(temp_json_md5, 'w', encoding='utf-8') as fj:
                        json.dump(data, fj, indent=2, ensure_ascii=False)
                    os.replace(temp_json_md5, json_path)
                except Exception:
                    pass  # 持久化失败不影响主流程

            # 3. VSI/TIF 瓦片流式加载
            best_page = meta.get("best_page", 0)
            tile_size = meta["tile_config"]["size"]
            total_tiles = len(data["tasks"])
            task_logger.info(f"[协议] best_page={best_page}, tile_size={tile_size}, total_tiles={total_tiles}")
            task_logger.info(f"[加载] 打开 TIFF page={best_page}: {os.path.basename(src_path)}")
            f_handler.flush()
            # sequential 模式要求 tasks 按 TIFF 内部存储顺序（行优先，y升序）逐块读取。
            # 当前 Planner 生成 tasks 的顺序满足此约束。重排 tasks 数组会导致性能骤降或读取错误。
            vips_img = pyvips.Image.new_from_file(src_path, page=best_page, access="sequential")

            # ===================== 【新增】切片失败计数器 =====================
            failed_tiles = 0
            # ====================================================================
            
            # ===================== 每批检出直接写入 Parquet（ParquetWriter 流式追加，不攒批）=====================
            total_detected = 0  # 累计检测目标总数
            # 显式 schema，避免 polygon_abs 嵌套列表推断失败
            parquet_schema = pa.schema([
                ("abs_x", pa.float64()),
                ("abs_y", pa.float64()),
                ("confidence", pa.float64()),
                ("polygon_abs", pa.list_(pa.list_(pa.float64()))),
                ("bbox_abs", pa.list_(pa.float64())),
                ("tile_id", pa.string()),
            ])
            # ================================================================================================

            tasks = data["tasks"]
            total_tasks = len(tasks)
            progress_interval = max(1, total_tasks // 10)  # 每 10% 记一行进度（文件日志）
            pbar = tqdm(total=total_tasks, desc=f"[{file_id}]", unit="tile", position=0, leave=True)

            # 4. 批量推理核心循环
            for i in range(0, total_tasks, self.batch_size):
                batch_tasks = tasks[i : i + self.batch_size]
                batch_paths = []
                batch_offsets = []
                
                # --- 阶段 A: 并行裁剪与写盘 (PNG 中转) ---
                for t_idx, task in enumerate(batch_tasks):
                    temp_tile_path = os.path.join(self.temp_dir, f"tmp_{file_id}_{i+t_idx}.png")
                    try:
                        x_off, y_off = task["offset"]
                        region = vips_img.crop(x_off, y_off, 
                                             min(tile_size, vips_img.width - x_off), 
                                             min(tile_size, vips_img.height - y_off))
                        region.write_to_file(temp_tile_path, compression=0)
                        batch_paths.append(temp_tile_path)
                        batch_offsets.append((x_off, y_off, task["task_id"]))
                    except Exception as e:
                        # ===================== 【修改】切片失败记录严重警告并计数 =====================
                        task_logger.critical(f"切片 {task['task_id']} 裁剪失败: {e}")
                        failed_tiles += 1
                        # ============================================================================

                # --- 阶段 B: GPU 批量推理 ---
                if batch_paths:
                    # 使用外置配置的置信度阈值
                    results = self.model.predict(batch_paths, conf=self.conf_threshold, verbose=False)
                    
                    # --- 阶段 C: 绝对坐标回溯 ---
                    batch_results = []
                    for r_idx, res in enumerate(results):
                        x_off, y_off, tid = batch_offsets[r_idx]
                        if res.masks and res.boxes:
                            n_masks, n_boxes = len(res.masks.xy), len(res.boxes.data)
                            if n_masks != n_boxes:
                                task_logger.warning(f"tile {tid}: masks={n_masks} ≠ boxes={n_boxes}，截断到 min")
                            num_items = min(n_masks, n_boxes)
                            for m_idx in range(num_items):
                                mask_xy = res.masks.xy[m_idx]
                                bbox = res.boxes.data[m_idx].cpu().numpy()
                                batch_results.append({
                                    "abs_x": (bbox[0] + bbox[2] + 2*x_off) / 2,
                                    "abs_y": (bbox[1] + bbox[3] + 2*y_off) / 2,
                                    "confidence": float(bbox[4]),
                                    "polygon_abs": (mask_xy + np.array([x_off, y_off])).tolist(),
                                    "bbox_abs": [float(bbox[0]+x_off), float(bbox[1]+y_off),
                                                float(bbox[2]+x_off), float(bbox[3]+y_off)],
                                    "tile_id": tid
                                })

                    # --- 阶段 C2: 本批检出直接写入 Parquet（不攒批，每批落地）---
                    if batch_results:
                        df_batch = pd.DataFrame(batch_results)
                        table = pa.Table.from_pandas(df_batch, schema=parquet_schema)
                        if parquet_writer is None:
                            parquet_writer = pq.ParquetWriter(parquet_path + ".tmp", parquet_schema)
                        parquet_writer.write_table(table)
                        total_detected += len(batch_results)

                    # ===================== 按需清理显存，兼顾稳定性和速度 =====================
                    del results  # 立即删除 results 变量，释放引用
                    if torch.cuda.is_available():
                        current_vram = torch.cuda.memory_reserved() / 1e6
                        if current_vram > 6000:  # 6000MB = 6GB
                            torch.cuda.empty_cache()
                            torch.cuda.ipc_collect()
                    # =========================================================================

                # --- 阶段 D: 回收 ---
                for p in batch_paths:
                    if os.path.exists(p): os.remove(p)

                batch_end = min(i + self.batch_size, total_tasks)
                pbar.update(len(batch_tasks))
                pbar.set_postfix({"显存": f"{self.get_gpu_mem():.0f}MB", "检出": total_detected})
                if batch_end % progress_interval < self.batch_size:
                    task_logger.info(f"[进度] 已处理 {batch_end}/{total_tasks} tiles | 检出: {total_detected} | 显存: {self.get_gpu_mem():.0f}MB")
                f_handler.flush()
            pbar.close()
            
            # ===================== 【新增】切片失败统计告警 =====================
            if failed_tiles > 0:
                task_logger.warning(f"⚠️ 本次推理共 {failed_tiles} 个切片失败，结果可能不全！")
            # ====================================================================

            # --- 5. 结果持久化 (原子化写入检测结果) ---
            temp_parquet = parquet_path + ".tmp"
            # ===================== 流式写入剩余结果 + 关闭 writer =====================
            if parquet_writer is not None:
                parquet_writer.close()
            else:
                # 没有任何检出：用显式 schema 写空文件，避免列类型随 pandas 推断漂移
                empty_table = pa.Table.from_pylist([], schema=parquet_schema)
                pq.write_table(empty_table, temp_parquet)
            # ======================================================================

            os.replace(temp_parquet, parquet_path)

            # 校验：parquet实际行数 vs detected_count
            final_count = total_detected
            try:
                df_check = pd.read_parquet(parquet_path)
                parquet_rows = len(df_check)
                if parquet_rows == final_count:
                    task_logger.info(f"[完成] parquet={parquet_path}")
                    task_logger.info(f"[校验] detected_count={final_count}, parquet行数={parquet_rows} ✓ 一致")
                else:
                    task_logger.error(f"[校验] ⚠️ 数量不一致！detected_count={final_count}, parquet行数={parquet_rows}")
            except Exception:
                task_logger.warning(f"[校验] 无法读取parquet验证行数")

            elapsed = time.time() - t_start
            task_logger.info(f"[耗时] {elapsed:.1f}秒 | {total_tasks} tiles | {failed_tiles} 失败 | {final_count} 检出")

            # --- 6. 反馈状态 (原子化写入 JSON 任务书) ---
            data["global_status"] = "success"
            data["finish_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            data["detected_count"] = final_count
            data["failed_tiles"] = failed_tiles
            data["retry_count"] = 0
            data["metadata"]["infer_config_hash"] = self.infer_config_hash
            data["metadata"]["infer_config"] = dict(self.infer_config)

            temp_json = json_path + ".tmp"
            with open(temp_json, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            os.replace(temp_json, json_path)
            task_logger.info(f"任务单状态已原子化更新完成。")
            f_handler.flush()
            return "success"

        except SourceMissingError as e:
            task_logger.error(f"源图不存在: {e}\n{traceback.format_exc()}")
            f_handler.flush()
            self.archive_error_task(json_path, data, str(e), task_logger, error_type="source_missing")
            return "archived"

        except MD5MismatchError as e:
            task_logger.error(f"源图 MD5 不一致: {e}\n{traceback.format_exc()}")
            f_handler.flush()
            self.archive_error_task(json_path, data, str(e), task_logger, error_type="md5_mismatch")
            return "archived"

        except ValueError as e:
            task_logger.error(f"任务单结构错误: {e}\n{traceback.format_exc()}")
            f_handler.flush()
            self.archive_error_task(json_path, data, str(e), task_logger, error_type="invalid_task_schema")
            return "archived"

        except Exception as e:
            retry_count = data.get("retry_count", 0) + 1
            data["retry_count"] = retry_count
            task_logger.warning(f"推理中断 (重试次数: {retry_count}/{self.max_retries}): {e}\n{traceback.format_exc()}")
            f_handler.flush()

            if retry_count >= self.max_retries:
                self.archive_error_task(json_path, data,
                                        f"达到重试上限({self.max_retries})，最后一次报错: {str(e)}",
                                        task_logger, error_type="retry_exhausted")
                return "archived"
            else:
                temp_json = json_path + ".tmp"
                with open(temp_json, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                os.replace(temp_json, json_path)
                return "retrying"

        finally:
            # 确保 ParquetWriter 在任何路径下都被关闭（防止 Windows 文件句柄锁）
            if parquet_writer is not None:
                try:
                    parquet_writer.close()
                except Exception:
                    pass

            # 释放 TIFF 文件句柄（防止 Windows 文件占用锁定）
            if vips_img is not None:
                try:
                    del vips_img
                except Exception:
                    pass

            # 强制垃圾回收（函数退出时栈帧释放，引用自动归零）
            gc.collect()
            
            # ===================== 【新增】彻底清理当前任务专属临时 PNG 文件 =====================
            try:
                temp_pattern = os.path.join(self.temp_dir, f"tmp_{file_id}_*.png")
                for temp_file in glob.glob(temp_pattern):
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
            except Exception:
                pass  # 忽略清理失败，不影响程序
            # =======================================================================================
            
            # 彻底释放日志资源
            try:
                f_handler.flush()
                f_handler.close()
                task_logger.removeHandler(f_handler)
            except Exception:
                pass  # 忽略日志释放失败，避免程序崩溃

    def audit_tasks(self, task_input_dir, model_path="", batch_size=0, conf_threshold=0, max_retries=0):
        """
        对账：扫描任务JSON与结果parquet，报告完成/失败/遗漏。
        终端只打摘要，详细信息写入 logs/integrity/ 永久留存。
        """
        import pathlib

        def emit(line):
            """仅收集到行缓冲列表（写入完整性日志），不打印终端"""
            lines.append(line)

        lines = []  # 收集所有输出，最后写入日志文件
        emit("=" * 60)
        emit("  推理任务对账 — 详细报告")
        emit("=" * 60)

        # === 1. 扫描主任务目录（排除 Error_Samples）===
        json_files = [p for p in pathlib.Path(task_input_dir).rglob("*.json")
                      if "Error_Samples" not in p.parts and p.name != ".planner_state.json"]

        # === 2. 扫描 Error_Samples 中的失败任务 ===
        error_samples_files = []  # [(json_path, error_details)]
        for root, _, files in os.walk(task_input_dir):
            if "Error_Samples" in root.split(os.sep):
                for f in files:
                    if f.endswith('.json'):
                        jp = os.path.join(root, f)
                        try:
                            with open(jp, 'r', encoding='utf-8') as jf:
                                jd = json.load(jf)
                            detail = jd.get("error_details", "无详情")
                            et = jd.get("error_type")
                            if et:
                                detail = f"[{et}] {detail}"
                            error_samples_files.append((jp, detail))
                        except Exception:
                            sidecar = jp + ".error.txt"
                            detail = "JSON文件损坏"
                            if os.path.exists(sidecar):
                                try:
                                    with open(sidecar, 'r', encoding='utf-8') as sf:
                                        detail = f"JSON文件损坏 | {sf.read().strip().replace(chr(10), ' | ')}"
                                except Exception:
                                    pass
                            error_samples_files.append((jp, detail))

        # === 3. 分类统计主目录任务 ===
        success_list = []   # [(json_path, detected_count, failed_tiles, retry_count)]
        config_mismatch = []  # [(json_path, stored_hash)]
        pending_list = []   # [json_path]
        failed_list = []    # [(json_path, error_details)]
        other_list = []     # [(json_path, status)]
        total_expected_tiles = 0
        detail_rows = []    # [(fid, source, md5, tiles, detected, failed_ts, retry)]  逐任务明细表

        for jp in json_files:
            try:
                with open(jp, 'r', encoding='utf-8') as f:
                    jd = json.load(f)
            except Exception:
                failed_list.append((str(jp), "JSON文件损坏，无法读取"))
                continue

            status = jd.get("global_status", "unknown")
            meta = jd.get("metadata", {})
            total_expected_tiles += meta.get("total_tiles", 0)
            fid = os.path.splitext(os.path.basename(jp))[0]

            if status == "success":
                dc = jd.get("detected_count", 0)
                ft = jd.get("failed_tiles", 0)
                rc = jd.get("retry_count", 0)
                success_list.append((str(jp), dc, ft, rc))
                cfg_hash = meta.get("infer_config_hash")
                if cfg_hash != self.infer_config_hash:
                    config_mismatch.append((str(jp), cfg_hash))
                detail_rows.append((fid,
                                    meta.get("source_path", ""),
                                    meta.get("expected_md5", "")[:16] if meta.get("expected_md5") else "",
                                    meta.get("total_tiles", 0),
                                    dc, ft, rc))
            elif status == "pending":
                pending_list.append(str(jp))
            elif status == "failed":
                failed_list.append((str(jp), jd.get("error_details", "无详情")))
            else:
                other_list.append((str(jp), status))

        total_json = len(json_files)

        # === 4. 扫描所有 parquet 结果 ===
        parquet_map = {}  # {file_id: (path, row_count)}
        if os.path.exists(self.results_root):
            for root, _, files in os.walk(self.results_root):
                for f in files:
                    if f.endswith('.parquet'):
                        pp = os.path.join(root, f)
                        fid = os.path.splitext(f)[0]
                        try:
                            df = pd.read_parquet(pp)
                            parquet_map[fid] = (pp, len(df))
                        except Exception:
                            parquet_map[fid] = (pp, None)  # 损坏

        # === 5. 逐项对账（详细写入完整性日志）===
        emit(f"\n主目录任务: {total_json} 个 | 预计切块: {total_expected_tiles} tiles")
        emit(f"  成功: {len(success_list)}")
        emit(f"  待处理: {len(pending_list)}")
        emit(f"  失败: {len(failed_list)}")
        if other_list:
            emit(f"  其他状态: {len(other_list)}")

        # 已归档的失败任务
        if error_samples_files:
            emit(f"\n📦 已归档失败任务 (Error_Samples): {len(error_samples_files)} 个")
            for jp, err in error_samples_files:
                fid = os.path.splitext(os.path.basename(jp))[0]
                emit(f"  {fid}")
                emit(f"    原因: {err[:200]}")

        # 检查 success 任务的 parquet
        missing_parquet = []
        count_mismatch = []
        partial_failures = []  # failed_tiles > 0，内容不完整
        recovered_tasks = []   # retry_count > 0，曾经过自动恢复
        verified = 0
        for jp, detected_count, failed_tiles, retry_count in success_list:
            fid = os.path.splitext(os.path.basename(jp))[0]
            if failed_tiles > 0:
                partial_failures.append((jp, failed_tiles))
            if fid not in parquet_map:
                missing_parquet.append((jp, detected_count))
            else:
                pp, rows = parquet_map[fid]
                if rows is None:
                    count_mismatch.append((jp, pp, detected_count, "parquet损坏无法读取"))
                elif rows != detected_count:
                    count_mismatch.append((jp, pp, detected_count, rows))
                else:
                    if retry_count > 0:
                        recovered_tasks.append((jp, retry_count))
                    else:
                        verified += 1

        emit(f"\n结果parquet: {len(parquet_map)} 个")

        if config_mismatch:
            emit(f"\n⚠️ 推理配置 hash 不一致 ({len(config_mismatch)} 个 success 任务):")
            for jp, h in config_mismatch:
                emit(f"  {os.path.splitext(os.path.basename(jp))[0]}")
                emit(f"    记录: {h or '无'} | 当前: {self.infer_config_hash}")

        if verified > 0:
            emit(f"\n✅ 一次成功: {verified} 个 (detected_count = parquet行数)")

        if recovered_tasks:
            emit(f"\n🔄 经重试恢复: {len(recovered_tasks)} 个 (数据完整，但过程曾有波折):")
            for jp, rc in recovered_tasks:
                fid = os.path.splitext(os.path.basename(jp))[0]
                emit(f"  {fid}  (retry={rc})")
                emit(f"    日志: {os.path.join(self.logs_root, os.path.basename(os.path.dirname(jp)), f'{fid}.log')}")

        if missing_parquet:
            emit(f"\n❌ 缺少parquet ({len(missing_parquet)} 个 success 任务没有结果文件):")
            for jp, dc in missing_parquet:
                fid = os.path.splitext(os.path.basename(jp))[0]
                emit(f"  {fid}")
                emit(f"    JSON: {jp}  (detected_count={dc})")
                emit(f"    日志: {os.path.join(self.logs_root, os.path.basename(os.path.dirname(jp)), f'{fid}.log')}")

        if count_mismatch:
            emit(f"\n⚠️ 数量不一致 ({len(count_mismatch)} 个 detected_count ≠ parquet行数):")
            for jp, pp, dc, rows in count_mismatch:
                fid = os.path.splitext(os.path.basename(jp))[0]
                emit(f"  {fid}")
                emit(f"    JSON detected_count={dc}, parquet行数={rows}")

        if partial_failures:
            emit(f"\n⚠️ 内容不完整 ({len(partial_failures)} 个任务有切片失败，该区域气孔数据缺失):")
            for jp, ft in partial_failures:
                fid = os.path.splitext(os.path.basename(jp))[0]
                emit(f"  {fid}  (failed_tiles={ft})")
                emit(f"    日志: {os.path.join(self.logs_root, os.path.basename(os.path.dirname(jp)), f'{fid}.log')}")

        if pending_list:
            emit(f"\n⏳ 待处理 ({len(pending_list)} 个 pending):")
            for jp in pending_list:
                fid = os.path.splitext(os.path.basename(jp))[0]
                emit(f"  {fid}")
                emit(f"    日志: {os.path.join(self.logs_root, os.path.basename(os.path.dirname(jp)), f'{fid}.log')}")

        if failed_list:
            emit(f"\n❌ 失败 ({len(failed_list)} 个 failed，在主目录未归档):")
            for jp, err in failed_list:
                fid = os.path.splitext(os.path.basename(jp))[0]
                emit(f"  {fid}")
                emit(f"    原因: {err[:200]}")
                emit(f"    日志: {os.path.join(self.logs_root, os.path.basename(os.path.dirname(jp)), f'{fid}.log')}")

        # === 6. 逐任务明细表（证据链核心，仅写入完整性日志）===
        if detail_rows:
            emit(f"\n{'='*100}")
            emit(f"  成功任务明细表（证据链：源图 → MD5 → 切块 → 检出 → 完整性）")
            emit(f"{'='*100}")
            emit(f"{'任务ID':<45} {'源图':<30} {'MD5(前16位)':<18} {'tiles':>7} {'检出':>7} {'失败':>5} {'重试':>4}")
            emit("-" * 120)
            for fid, src, md5_prefix, tiles, dc, ft, rc in detail_rows:
                src_name = os.path.basename(src) if src else "-"
                emit(f"{fid:<45} {src_name:<30} {md5_prefix:<18} {tiles:>7} {dc:>7} {ft:>5} {rc:>4}")
            emit("-" * 120)

        # === 7. 汇总 ===
        problems = (len(missing_parquet) + len(count_mismatch) + len(partial_failures)
                    + len(pending_list) + len(failed_list) + len(error_samples_files)
                    + len(config_mismatch))
        if problems == 0:
            if recovered_tasks:
                emit(f"\n[对账] ✅ 全部 {total_json} 个任务数据完整。")
                emit(f"[对账] ⚠️ 其中 {len(recovered_tasks)} 个经历过自动重试恢复，建议查看日志确认重试原因不影响科研结论。")
            else:
                emit(f"\n[对账] ✅ 全部 {total_json} 个任务完成，数据完整无异常。")
        else:
            emit(f"\n[对账] ❌ {problems} 个任务有异常:")
            emit(f"  缺parquet: {len(missing_parquet)} | 数量不一致: {len(count_mismatch)} | 切片失败: {len(partial_failures)}")
            emit(f"  pending: {len(pending_list)} | failed: {len(failed_list)} | 已归档: {len(error_samples_files)}")
            emit(f"  配置不一致: {len(config_mismatch)}")
            emit("[对账] 上方列出了每个异常任务对应的日志路径，请逐项排查。")
        emit("")

        # === 8. 写入数据完整性报告（永久留存）===
        os.makedirs(self.integrity_log_dir, exist_ok=True)
        integrity_path = os.path.join(
            self.integrity_log_dir,
            f"worker_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        try:
            with open(integrity_path, 'w', encoding='utf-8') as inf:
                inf.write(f"=== 数据完整性报告 | Worker | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                inf.write(f"任务目录: {task_input_dir}\n")
                inf.write(f"结果目录: {self.results_root}\n")
                inf.write(f"[运行配置] 模型: {model_path}\n")
                inf.write(f"[运行配置] batch_size={batch_size}, conf_threshold={conf_threshold}, max_retries={max_retries}\n")
                inf.write(f"[运行配置] infer_config_hash: {self.infer_config_hash}\n")
                inf.write(f"[运行配置] model_md5: {self.model_md5[:16]}... plugin_md5: {self.plugin_md5[:16]}...\n")
                inf.write(f"[运行配置] 运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                for line in lines:
                    inf.write(line + "\n")
            self._term("INFO", f"[完整性报告] 已写入: {integrity_path}")
        except Exception as e:
            self._term("WARNING", f"[完整性报告] 写入失败: {e}")

        # === 9. 终端摘要（只打关键数字和结论）===
        self._term("INFO", "==== 推理结果对账 ====")
        self._term("INFO", f"主目录: {total_json} 个JSON | 预计切块: {total_expected_tiles} tiles")
        self._term("INFO", f"成功: {len(success_list)} | 待处理: {len(pending_list)} | 失败: {len(failed_list)}")
        if error_samples_files:
            self._term("INFO", f"已归档: {len(error_samples_files)} 个在 Error_Samples")
        self._term("INFO", f"一次成功: {verified} | 经重试恢复: {len(recovered_tasks)}")
        self._term("INFO", f"parquet: {len(parquet_map)} 个 | 缺parquet: {len(missing_parquet)} | 数量不一致: {len(count_mismatch)}")
        if config_mismatch:
            self._term("WARNING", f"推理配置不一致: {len(config_mismatch)} 个 success 任务（详见完整性日志）")

        if problems == 0:
            if recovered_tasks:
                self._term("INFO", f"[对账] ✅ 全部 {total_json} 个任务数据完整，{len(recovered_tasks)} 个经重试恢复，建议查看日志。")
            else:
                self._term("INFO", f"[对账] ✅ 全部 {total_json} 个任务完成，数据完整无异常。")
        else:
            self._term("WARNING", f"[对账] ❌ {problems} 个任务有异常（缺parquet:{len(missing_parquet)} 不一致:{len(count_mismatch)} 切片失败:{len(partial_failures)} pending:{len(pending_list)} failed:{len(failed_list)} 归档:{len(error_samples_files)} 配置不一致:{len(config_mismatch)}），详见完整性日志。")

if __name__ == "__main__":
    # ===================== 【全部可调节参数 · 集中配置区】 =====================
    # 1. 模型权重路径（yolo11m-seg + HighRes Proto, stride=2, mask 400×400）
    MODEL_WEIGHTS = os.environ.get("PLINE_MODEL_PATH") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "yolo11m_hr_proto_best.pt")
    
    # 2. 任务文件目录（存放JSON任务单的文件夹）
    try:
        from .pipeline_naming import TASKS_DIR as TASK_INPUT_DIR
    except ImportError:
        from pipeline_naming import TASKS_DIR as TASK_INPUT_DIR
    
    # 4. 批次大小（RTX4060 8GB显存：4为最优值，越大越快，爆显存就改小）
    BATCH_SIZE = int(os.environ.get("PLINE_BATCH_SIZE", "4"))

    # 5. 最大重试次数（任务失败自动重试次数）
    MAX_RETRIES = int(os.environ.get("PLINE_MAX_RETRIES", "3"))

    # 6. 检测置信度阈值（核心！≤该值的目标会被过滤，解决漏检改0.1）
    CONF_THRESHOLD = float(os.environ.get("PLINE_CONF_THRESHOLD", "0.1"))
    # =========================================================================

    # 初始化工作器（传入所有参数）
    worker = VSITaskWorker(
        model_path=MODEL_WEIGHTS,
        batch_size=BATCH_SIZE,
        max_retries=MAX_RETRIES,
        conf_threshold=CONF_THRESHOLD
    )
    
    import pathlib, sys

    # 默认阻止空闲睡眠；--no-keep-awake 可关闭。
    raw_args = sys.argv[1:]
    keep_awake = '--no-keep-awake' not in raw_args
    task_args = [a for a in raw_args if not a.startswith('--')]
    unknown_flags = [a for a in raw_args if a.startswith('--') and a not in ('--keep-awake', '--no-keep-awake')]
    if unknown_flags:
        worker._term("WARNING", f"[参数] 忽略未知开关: {', '.join(unknown_flags)}")

    # 支持命令行指定单个任务JSON：python infer_stomata.py [task_xxx.json 或 完整路径]
    all_tasks = [p for p in pathlib.Path(TASK_INPUT_DIR).rglob("*.json")
                 if "Error_Samples" not in p.parts and p.name != ".planner_state.json"]

    if task_args:
        target = task_args[0]
        # 支持只传文件名、部分路径、或完整路径（自动统一分隔符）
        target_norm = os.path.normpath(target)
        if os.path.isabs(target_norm):
            matches = [p for p in all_tasks if str(p) == target_norm]
        else:
            matches = [p for p in all_tasks
                       if str(p.name) == target or str(p.name) == target + '.json'
                       or target.replace('.json', '') in str(p.name)
                       or str(os.path.normpath(p)).endswith(target_norm)]
        if matches:
            all_tasks = matches[:1]
            worker._term("INFO", f"[单任务模式] 指定: {all_tasks[0].name}")
        else:
            worker._term("WARNING", f"未找到匹配任务: {target}")
            sys.exit(0)

    if not all_tasks:
        worker._term("WARNING", f"提示: 在目录 {TASK_INPUT_DIR} 下未发现任务单。")
    else:
        # ========== 段一：启动宣告 ==========
        worker._term("INFO", "==== 启动推理 ====")
        worker._term("INFO", f"[配置] 模型: {MODEL_WEIGHTS}")
        worker._term("INFO", f"[配置] batch_size={BATCH_SIZE}, conf={CONF_THRESHOLD}, max_retries={MAX_RETRIES}")
        worker._term("INFO", f"[配置] 任务目录: {TASK_INPUT_DIR}")
        worker._term("INFO", f"[扫描] 发现 {len(all_tasks)} 个任务JSON")
        # ==================================

        # ========== 电源：仅阻止空闲自动睡眠 ==========
        # 不能阻止合盖睡眠、手动睡眠/关机、Windows 更新重启、断电/蓝屏。
        keeper = KeepAwake(enabled=keep_awake, log=worker._term)
        if keep_awake:
            keeper.enable()
            atexit.register(keeper.disable)   # 正常退出时恢复；异常退出由线程结束自动释放
        else:
            worker._term("INFO", "[电源] keep-awake 已关闭 (--no-keep-awake)")
        # ==============================================

        # ========== 段二：逐任务处理（终端静默，细节走文件） ==========
        cnt_success = 0
        cnt_skipped_success = 0
        cnt_skipped_failed = 0
        cnt_archived = 0
        cnt_retrying = 0
        cnt_invalid_json = 0
        cnt_unreadable = 0
        cnt_crashed = 0

        for idx, task_file in enumerate(all_tasks, 1):
            worker._term("INFO", f"[处理] {idx}/{len(all_tasks)}: {pathlib.Path(task_file).stem}")
            try:
                status = worker.process_task(str(task_file))
            except Exception as e:
                cnt_crashed += 1
                worker._term("ERROR", f"[崩溃] {pathlib.Path(task_file).stem}: {e}")
                continue
            if status == "success":
                cnt_success += 1
            elif status == "skipped_success":
                cnt_skipped_success += 1
            elif status == "skipped_failed":
                cnt_skipped_failed += 1
            elif status == "archived":
                cnt_archived += 1
            elif status == "retrying":
                cnt_retrying += 1
            elif status == "invalid_json":
                cnt_invalid_json += 1
            elif status == "unreadable_transient":
                cnt_unreadable += 1

        # ========== 段三：对账收尾 ==========
        worker._term("INFO", "==== 推理完成 ====")
        total_processed = cnt_success + cnt_archived + cnt_invalid_json  # 实际处理过的
        total_skipped = cnt_skipped_success + cnt_skipped_failed
        worker._term("INFO", f"[汇总] 处理: {total_processed} | 跳过(success): {cnt_skipped_success} | 跳过(failed): {cnt_skipped_failed} | 归档: {cnt_archived} | 重试: {cnt_retrying} | 坏JSON: {cnt_invalid_json} | 临时不可读: {cnt_unreadable} | 崩溃: {cnt_crashed}")
        if cnt_crashed:
            worker._term("ERROR", f"[汇总] {cnt_crashed} 个任务因未捕获异常中止，详见上方错误")
        worker.audit_tasks(TASK_INPUT_DIR, model_path=MODEL_WEIGHTS, batch_size=BATCH_SIZE, conf_threshold=CONF_THRESHOLD, max_retries=MAX_RETRIES)