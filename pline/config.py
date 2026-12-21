# -*- coding: utf-8 -*-
"""
config.py — 管线参数默认值 + 路径解析 (只依赖标准库)
=====================================================

【第一次使用：通常只需要改 DEFAULT_DATA_PATH】
--------------------------------------------------------------------------
1) 找到下面的 DEFAULT_DATA_PATH，填原始图目录的绝对路径，例如：
       DEFAULT_DATA_PATH = r"D:/your_data/0_Raw_Images_Tiled"
   程序会自动把它的上一级识别为数据根（locate_layout）。
2) 在仓库根目录运行： python run_pipeline.py
   结果默认写到 仓库根/pline_result/。
3) 想先看看目录结构（不跑管线）：
   python run_pipeline.py --scan-data D:/your_data/0_Raw_Images_Tiled

约定的数据目录结构（叶片文件夹名可自定义，但建议保留 Blade_No.XX 前缀，
阶段 1 会按它给任务分组）：

    <数据根>/
        0_Raw_Images_Tiled/
            Blade_No.01_Example/
                Tip/Front/Shot_xxx.tif
                Base/Back/Shot_yyy.tif
                ...
        其他目录随意

【指定数据目录的三种方式（优先级从高到低）】
--------------------------------------------------------------------------
1. 命令行:   python run_pipeline.py --data-root D:/my_data/0_Raw_Images_Tiled
2. 环境变量: PLINE_DATA_ROOT=D:/my_data/0_Raw_Images_Tiled
3. 本文件:   DEFAULT_DATA_PATH = r"D:/my_data/0_Raw_Images_Tiled"

补充：
- 原始图目录不叫 0_Raw_Images_Tiled 时，用 --raw-dir 直接指定；
- 结果不想放在仓库根时，用 --result-root 指定；
- 只传 --raw-dir 时，数据根自动取它的上一级。

【常改参数在哪里】
--------------------------------------------------------------------------
- 切图大小 / 重叠      → DEFAULT_PLAN_PARAMS
- 模型路径 / 置信度    → DEFAULT_INFER_PARAMS
- 过滤阈值 / 物理标定  → DEFAULT_FILTER_PARAMS
- 边界兜底 / 出图缩放  → DEFAULT_BOUNDARY_PARAMS

改完参数直接重跑即可：filter / boundary 会把参数算进配置哈希，旧的
结果自动判定为过期并重算；batch_size 不参与哈希，改它不会触发重算。
注意 MICRON 在 filter 和 boundary 两处必须相同（preflight 会校验）。

【环境变量（入口会自动写入，一般不用手动设置）】
--------------------------------------------------------------------------
  PLINE_DATA_ROOT       数据根
  PLINE_RAW_DIR         原始 TIFF 根 (默认 <data_root>/0_Raw_Images_Tiled)
  PLINE_RESULT_ROOT     结果根 (默认 <仓库根>/pline_result)
  PLINE_MODEL_PATH      模型权重
  PLINE_CONF_THRESHOLD  推理置信度下限
  PLINE_BATCH_SIZE      推理批量
  PLINE_MAX_RETRIES     推理最大重试次数

入口在首次 import pipeline_naming 之前调用 apply_env()，让各阶段的模块级
目录常量读到同一次运行的路径。单独运行某个阶段脚本时，可用上述环境变量覆盖。
"""

import hashlib
import json
import os

_PLINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_PLINE_DIR)

ALL_STAGES = ("plan", "infer", "filter", "trace", "boundary")
IMAGE_EXTS = (".vsi", ".tif", ".tiff")
RAW_SUBDIR = "0_Raw_Images_Tiled"
DEFAULT_RESULT_DIRNAME = "pline_result"

# ==============================================================================
# 1. 数据路径 —— 大多数使用者只需要改这一行
# ==============================================================================
# 填原始图目录的绝对路径（即直接包含 .tif/.vsi 的那一层，本项目约定
# 目录名为 0_Raw_Images_Tiled）。Windows 建议用 r"..." 原始字符串。
# 程序会自动把它的上一级识别为数据根。
# 如果原始图目录不叫 0_Raw_Images_Tiled，请改用 --raw-dir 指定。
# 优先级：--data-root  >  PLINE_DATA_ROOT  >  本值。
# 留空（""）时，必须通过 --data-root 或 PLINE_DATA_ROOT 指定。
#
# 注意：管线用“源图绝对路径”的 MD5 作为一张图的身份标识。
# 同一批图不要在不同路径之间来回切换，否则旧产物会被当成另一张图。
DEFAULT_DATA_PATH = r""

# ==============================================================================
# 2. 切图参数 —— 阶段 1 (1_plan_tiles.py)
# ==============================================================================
DEFAULT_PLAN_PARAMS = {
    # 单个切片边长 (px)。显存/内存紧张可降到 640；不建议远大于训练尺寸
    "tile_size": 800,
    # 相邻切片重叠比例 (0~1)。0.2 表示步长 stride = 800×(1-0.2) = 640
    "overlap_ratio": 0.2,
}

# ==============================================================================
# 3. 推理参数 —— 阶段 2 (2_infer_stomata.py)
# ==============================================================================
DEFAULT_INFER_PARAMS = {
    # 模型权重路径。换模型时改这里；默认取 pline/ 目录下的权重文件
    "model_path": os.path.join(_PLINE_DIR, "yolo11m_hr_proto_best.pt"),
    # 每批送入 GPU 的切片数。8GB 显存用 4；爆显存就调小（不影响重算判断）
    "batch_size": 4,
    # 单个任务失败后的最大重试次数，超过后移入 Error_Samples
    "max_retries": 3,
    # 推理置信度下限。调低召回更多但噪声更多；调高更保守
    "conf_threshold": 0.1,
}

# ==============================================================================
# 4. 过滤参数 —— 阶段 3 (3_filter_noise.py)
# ==============================================================================
DEFAULT_FILTER_PARAMS = {
    # NMS IoU 阈值。0 = 任何重叠都按面积分数压制低分框（去跨块重复）
    "IOU": 0.0,
    # 长宽比上限 AR=max(w,h)/min(w,h)。超过则判为细长噪声（调小更严）
    "AR_HI": 3.80,
    # bbox 面积下限 (px²)。低于则判为小噪声；
    # 换成像分辨率后需按 (0.48/MICRON)² 等比缩放
    "AREA_LO": 1656,
    # 置信度下限：低于它先判噪声，满足“方向救援”时再救回
    "CONF_LO": 0.30,
    # 方向救援的“高分邻居”阈值：只有 conf 高于此值的邻居才参与救援
    "HI_CONF": 0.80,
    # 退化椭圆阈值：拟合椭圆半长轴 > bbox 对角线 × 此值则剔除（畸形 mask）
    "DEGEN_RATIO": 2.0,
    # 方向救援半径 = 第 10 近邻距离中位数 × 此值（倍数）。调大救回更多
    "RESCUE_D_MULT": 0.25,
    # 方向救援条带宽度 = 救援半径 × 此值；判断水平/垂直邻居的容差
    "RESCUE_BAND": 0.25,
    # KNN 近邻数：用第 k 近邻距离判断孤立点（需与气孔排列密度匹配）
    "KNN_K": 10,
    # KNN 阈值 = 存活点 d_k 中位数 × 此值。调大更宽松，调小更严格
    "KNN_MULT": 2.0,
    # 物理像素尺寸 (µm/px)。必须与成像标定一致；
    # 且必须与 DEFAULT_BOUNDARY_PARAMS["MICRON"] 相同（preflight 会校验）
    "MICRON": 0.48,
    # Alpha Shape 半径 (mm)。调大边界更饱满、更易桥接空洞；
    # 调小边界更紧、更易碎片化。这是边界形状的主要开关
    "ALPHA_MM": 1.0,
    # 边界平滑窗口 σ（实际窗口长度 = 2σ+1）。调大更平滑，但可能削角
    "SMOOTH_SIGMA": 5,
    # 边界向质心内缩比例。0.95 = 缩 5%（面积约 -10%）；调小边界更靠内
    "SHRINK_FACTOR": 0.95,
}

# ==============================================================================
# 5. 边界 / 可视化参数 —— 阶段 5 (5_fit_boundary.py)
# ==============================================================================
# 重要：边界几何实际由阶段 3 计算并写入 grayline JSON。这里的 ALPHA_MM /
# SMOOTH_SIGMA 只在 grayline 缺参数时兜底；想改边界形状请改 DEFAULT_FILTER_PARAMS。
DEFAULT_BOUNDARY_PARAMS = {
    # Alpha Shape 半径兜底值 (mm)
    "ALPHA_MM": 1.0,
    # 平滑 σ 兜底值
    "SMOOTH_SIGMA": 5,
    # 物理像素尺寸 (µm/px)，必须与 filter 的 MICRON 相同
    "MICRON": 0.48,
    # 渲染缩放比例 (0~1)。只影响可视化大小和速度，不影响数据
    "VIZ_SCALE": 0.35,
}

# 参与“过滤配置哈希”的参数：改动其中任意一项，已有的 filtered 结果会被
# 判定为过期并自动重算。推理阶段另有自己的哈希（模型/插件/conf，不含 batch_size）。
FILTER_HASH_KEYS = (
    "IOU", "AR_HI", "AREA_LO", "DEGEN_RATIO", "CONF_LO",
    "RESCUE_D_MULT", "RESCUE_BAND", "KNN_K", "KNN_MULT",
    "MICRON", "ALPHA_MM", "SMOOTH_SIGMA", "SHRINK_FACTOR", "HI_CONF",
)
# 参与“阶段 5 配置哈希”的参数：只决定 boundary JSON / 渲染图是否过期，不改变几何
BOUNDARY_HASH_KEYS = ("ALPHA_MM", "SMOOTH_SIGMA", "MICRON", "VIZ_SCALE")


class ConfigError(ValueError):
    """配置或路径不完整。"""


def config_hash(params, keys):
    """对指定键集合生成稳定 MD5 (与 3/5 号脚本原有算法一致)。"""
    cfg = {k: params[k] for k in keys}
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.md5(blob).hexdigest()


def filter_hash(params):
    return config_hash(params, FILTER_HASH_KEYS)


def boundary_hash(params):
    return config_hash(params, BOUNDARY_HASH_KEYS)


def locate_layout(path):
    """从任意路径推断 (数据根, 原始图根)。

    支持以下输入:
      - 数据根本身，且其下有 0_Raw_Images_Tiled/；
      - 0_Raw_Images_Tiled 本身；
      - 0_Raw_Images_Tiled 内部的任意子目录（如某个叶片的 Middle/Back）；
      - 数据根下浅层（最多 3 层）任意位置的 0_Raw_Images_Tiled/。

    都识别不到时，把 path 当作数据根，原始图根为 path/0_Raw_Images_Tiled。
    """
    p = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(p):
        p = os.path.dirname(p)
    p = os.path.normpath(p)

    # 1) 当前路径或它的祖先就是 0_Raw_Images_Tiled
    cur = p
    while True:
        if os.path.basename(cur) == RAW_SUBDIR:
            return os.path.dirname(cur), cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    # 2) 当前路径下直接有 0_Raw_Images_Tiled
    direct = os.path.join(p, RAW_SUBDIR)
    if os.path.isdir(direct):
        return p, direct

    # 3) 向下浅层搜索（最多 3 层），兼容数据根里再套一层目录的布局
    candidates = []
    if os.path.isdir(p):
        for root, dirs, _ in os.walk(p):
            rel = os.path.relpath(root, p)
            depth = 0 if rel == "." else rel.count(os.sep) + 1
            if depth > 3:
                dirs[:] = []
                continue
            if os.path.basename(root) == RAW_SUBDIR:
                candidates.append((depth, root))
                dirs[:] = []  # 不进入原始图目录内部
                continue
            if depth == 3:
                dirs[:] = []
        if candidates:
            candidates.sort()
            found = candidates[0][1]
            return os.path.dirname(found), found

    # 4) 默认: path 视为数据根
    return p, os.path.join(p, RAW_SUBDIR)


def resolve_paths(data_root=None, raw_dir=None, result_root=None, environ=None):
    """解析三个根路径，返回绝对路径。

    优先级（从高到低）:
      data_root:   函数参数 > PLINE_DATA_ROOT > DEFAULT_DATA_PATH
      raw_dir:     函数参数 > PLINE_RAW_DIR > 自动识别（见 locate_layout）
      result_root: 函数参数 > PLINE_RESULT_ROOT > <仓库根>/pline_result

    data_root 既可以填数据根，也可以直接填 0_Raw_Images_Tiled 或它内部的
    子目录，程序会自动向上识别。只给 raw_dir 时，data_root 取它的上一级。
    三者都拿不到时抛 ConfigError。
    """
    env = os.environ if environ is None else environ
    data_cli = bool(data_root)
    data = data_root or env.get("PLINE_DATA_ROOT") or ""
    raw = raw_dir or ""

    # 未显式指定任何路径时，回退到本文件的 DEFAULT_DATA_PATH
    if not data and not raw and not env.get("PLINE_RAW_DIR"):
        data = DEFAULT_DATA_PATH

    if not data and not raw and not env.get("PLINE_RAW_DIR"):
        raise ConfigError(
            "未指定数据根：请填写 pline/config.py 的 DEFAULT_DATA_PATH，"
            "或传入 --data-root / 设置 PLINE_DATA_ROOT / PLINE_RAW_DIR。"
        )

    if data:
        data = os.path.abspath(os.path.expanduser(data))
    if raw:
        raw = os.path.abspath(os.path.expanduser(raw))
    elif not data_cli and env.get("PLINE_RAW_DIR"):
        # 显式 --data-root 优先于环境变量里的旧 PLINE_RAW_DIR
        raw = os.path.abspath(os.path.expanduser(env["PLINE_RAW_DIR"]))

    if raw:
        if not data:
            # 只给 raw_dir 时, 以它上一级作为数据根 (兼容旧的 RESEARCH_ROOT)
            data = os.path.dirname(raw)
    else:
        # 未显式给 raw_dir: 从 data 自动识别数据根 / 原始图根
        data, raw = locate_layout(data)

    result = result_root or env.get("PLINE_RESULT_ROOT") or ""
    if result:
        result = os.path.abspath(os.path.expanduser(result))
    else:
        result = os.path.join(PROJECT_ROOT, DEFAULT_RESULT_DIRNAME)

    return {
        "project_root": PROJECT_ROOT,
        "pipeline_dir": _PLINE_DIR,
        "data_root": data,
        "raw_dir": raw,
        "result_root": result,
    }


def _env_int(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def load_settings(args, environ=None):
    """从 CLI 参数 + 环境变量生成一次运行的完整配置。"""
    env = os.environ if environ is None else environ
    paths = resolve_paths(
        data_root=getattr(args, "data_root", None),
        raw_dir=getattr(args, "raw_dir", None),
        result_root=getattr(args, "result_root", None),
        environ=env,
    )

    infer_params = dict(DEFAULT_INFER_PARAMS)
    infer_params["model_path"] = env.get("PLINE_MODEL_PATH") or infer_params["model_path"]
    infer_params["batch_size"] = _env_int("PLINE_BATCH_SIZE", infer_params["batch_size"])
    infer_params["max_retries"] = _env_int("PLINE_MAX_RETRIES", infer_params["max_retries"])
    infer_params["conf_threshold"] = _env_float("PLINE_CONF_THRESHOLD", infer_params["conf_threshold"])

    settings = dict(paths)
    settings.update({
        "plan_params": dict(DEFAULT_PLAN_PARAMS),
        "infer_params": infer_params,
        "filter_params": dict(DEFAULT_FILTER_PARAMS),
        "boundary_params": dict(DEFAULT_BOUNDARY_PARAMS),
    })
    return settings


def apply_env(settings):
    """把路径与推理参数写入环境变量，供后续 import 的子模块和子进程继承。"""
    os.environ["PLINE_DATA_ROOT"] = settings["data_root"]
    os.environ["PLINE_RAW_DIR"] = settings["raw_dir"]
    os.environ["PLINE_RESULT_ROOT"] = settings["result_root"]
    infer = settings["infer_params"]
    os.environ.setdefault("PLINE_MODEL_PATH", infer["model_path"])
    os.environ.setdefault("PLINE_BATCH_SIZE", str(infer["batch_size"]))
    os.environ.setdefault("PLINE_MAX_RETRIES", str(infer["max_retries"]))
    os.environ.setdefault("PLINE_CONF_THRESHOLD", str(infer["conf_threshold"]))


def validate_params(kind, params):
    """返回配置错误列表 (空列表=通过)。"""
    errors = []
    if kind == "filter":
        required = list(FILTER_HASH_KEYS)
    elif kind == "boundary":
        required = list(BOUNDARY_HASH_KEYS)
    elif kind == "plan":
        required = ["tile_size", "overlap_ratio"]
    elif kind == "infer":
        required = ["model_path", "batch_size", "max_retries", "conf_threshold"]
    else:
        return ["未知参数类型: %s" % kind]

    missing = [k for k in required if k not in params]
    if missing:
        errors.append("%s 缺少参数: %s" % (kind, ", ".join(missing)))
        return errors

    if kind == "filter":
        checks = [
            ("IOU", 0 <= params["IOU"] <= 1, "0..1"),
            ("AR_HI", params["AR_HI"] > 1, ">1"),
            ("AREA_LO", params["AREA_LO"] >= 0, ">=0"),
            ("CONF_LO", 0 <= params["CONF_LO"] <= 1, "0..1"),
            ("HI_CONF", 0 <= params["HI_CONF"] <= 1, "0..1"),
            ("DEGEN_RATIO", params["DEGEN_RATIO"] > 0, ">0"),
            ("RESCUE_D_MULT", params["RESCUE_D_MULT"] > 0, ">0"),
            ("RESCUE_BAND", params["RESCUE_BAND"] > 0, ">0"),
            ("KNN_K", isinstance(params["KNN_K"], int) and params["KNN_K"] >= 1, "int>=1"),
            ("KNN_MULT", params["KNN_MULT"] > 0, ">0"),
            ("MICRON", params["MICRON"] > 0, ">0"),
            ("ALPHA_MM", params["ALPHA_MM"] > 0, ">0"),
            ("SMOOTH_SIGMA", params["SMOOTH_SIGMA"] >= 1, ">=1"),
            ("SHRINK_FACTOR", 0 < params["SHRINK_FACTOR"] <= 1, "(0,1]"),
        ]
    elif kind == "boundary":
        checks = [
            ("ALPHA_MM", params["ALPHA_MM"] > 0, ">0"),
            ("SMOOTH_SIGMA", params["SMOOTH_SIGMA"] >= 1, ">=1"),
            ("MICRON", params["MICRON"] > 0, ">0"),
            ("VIZ_SCALE", 0 < params["VIZ_SCALE"] <= 1, "(0,1]"),
        ]
    elif kind == "plan":
        checks = [
            ("tile_size", isinstance(params["tile_size"], int) and params["tile_size"] > 0, "int>0"),
            ("overlap_ratio", 0 <= params["overlap_ratio"] < 1, "[0,1)"),
        ]
    else:
        checks = [
            ("batch_size", isinstance(params["batch_size"], int) and params["batch_size"] >= 1, "int>=1"),
            ("max_retries", isinstance(params["max_retries"], int) and params["max_retries"] >= 1, "int>=1"),
            ("conf_threshold", 0 <= params["conf_threshold"] <= 1, "0..1"),
        ]

    for key, ok, expected in checks:
        if not ok:
            errors.append("%s.%s=%r 不合法 (期望 %s)" % (kind, key, params[key], expected))
    return errors


def validate_physics(filter_params, boundary_params):
    """filter/boundary 共享的物理标定必须一致。"""
    errors = []
    if filter_params.get("MICRON") != boundary_params.get("MICRON"):
        errors.append(
            "filter.MICRON=%r 与 boundary.MICRON=%r 不一致"
            % (filter_params.get("MICRON"), boundary_params.get("MICRON"))
        )
    return errors
