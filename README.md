# Stomata Pipeline

气孔检测后处理管线：**切图规划 → YOLO 推理 → 噪声过滤 → 边界拟合 → 1 mm² 网格与可视化**。

输入为整叶或多位置拍摄的 TIFF/VSI 图像，输出为带绝对坐标的气孔掩码、过滤后检测框、叶片采样边界和有效 1 mm² 网格。

---

## 目录

- [环境依赖](#环境依赖)
- [数据目录](#数据目录)
- [快速开始](#快速开始)
- [命令行参数](#命令行参数)
- [管线阶段](#管线阶段)
- [输出目录](#输出目录)
- [主要参数](#主要参数)
- [模型](#模型)
- [常见问题](#常见问题)
- [附加工具](#附加工具)
- [许可证](#许可证)

---

## 环境依赖

- Python 3.9+
- 建议使用支持 CUDA 的 NVIDIA GPU；CPU 也可运行，但推理会慢很多
- 原生库：**libvips**（`pyvips` 的运行时依赖）

安装 Python 依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 已锁定本项目测试版本。PyTorch 请按本机 CUDA/CPU 环境选择对应 wheel；`ultralytics` 固定为 8.4.52。

> `pyvips` 需要先安装 libvips。Windows 上可用 conda 安装：`conda install -c conda-forge pyvips`，或按 libvips 官方说明配置好动态库后再 `pip install pyvips`。

---

## 数据目录

原始图按“数据根 / 原始图根 / 叶片文件夹”组织：

```
<DATA_ROOT>/
└── 0_Raw_Images_Tiled/
    ├── Blade_No.01_Example/
    │   ├── Tip/Front/Shot_0001.tif
    │   ├── Tip/Back/Shot_0002.tif
    │   └── ...
    └── Blade_No.02_Example/
        └── ...
```

支持：

- 任意深度的子目录（如 `Middle/Back/`）
- 叶片文件夹建议以 `Blade_No.XX` 开头；没有该前缀时会退而使用第一级文件夹名分组
- 格式：`.vsi`、`.tif`、`.tiff`

运行时可以把 `--data-root` 指向以下任意一种位置，程序会自动识别：

1. 数据根：`D:/your_data`
2. 原始图根：`D:/your_data/0_Raw_Images_Tiled`
3. 原始图根内部的任意子目录

也可以先用扫描命令确认识别结果：

```bash
python run_pipeline.py --scan-data D:/your_data/0_Raw_Images_Tiled
```

> **路径即身份**：管线用源图的绝对路径 MD5 作为图片标识。同一批图不要在不同路径之间移动，否则旧结果会被当成新图。

---

## 快速开始

### 1. 配置数据路径

编辑 `pline/config.py`：

```python
DEFAULT_DATA_PATH = r"D:/your_data/0_Raw_Images_Tiled"
```

也可以不改配置，运行时传入：

```bash
python run_pipeline.py --data-root D:/your_data/0_Raw_Images_Tiled
```

### 2. 启动自检

```bash
python run_pipeline.py --check-only
```

会检查目录、源图、输出可写、磁盘、依赖、CUDA、模型和插件。出现 `fatal` 时不会执行任何阶段。

### 3. 运行完整管线

```bash
python run_pipeline.py
```

默认依次执行：`plan → infer → filter → trace → boundary`。

### 4. 可选：先扫描目录结构

```bash
python run_pipeline.py --scan-data D:/your_data/0_Raw_Images_Tiled
```

显示识别到的数据根、原始图根、每个叶片的图像数量和分组依据。

---

## 命令行参数

| 参数 | 说明 |
|---|---|
| `--data-root PATH` | 数据根、原始图根或任意子目录 |
| `--raw-dir PATH` | 直接指定原始图根（目录名不必是 `0_Raw_Images_Tiled`） |
| `--result-root PATH` | 结果输出目录，默认 `./pline_result` |
| `--stages plan,infer,...` | 只跑指定阶段，默认全部 |
| `--skip-infer` | 跳过推理阶段 |
| `--force filter,boundary` | 强制重算指定阶段 |
| `--check-only` | 只做启动自检 |
| `--audit-only` | 不跑阶段，只做结果溯源对账 |
| `--continue-on-error` | 上游阶段失败后继续执行下游 |
| `--require-gpu` | CUDA 不可用视为致命错误 |
| `--require-data` | 自检时数据缺失也视为致命错误 |
| `--require-all-sources` | 原始图没有产出最终结果时判失败 |
| `--no-keep-awake` | 不阻止系统空闲睡眠 |
| `--scan-data [PATH]` | 只扫描目录结构后退出 |

示例：

```bash
# 只跑规划和推理
python run_pipeline.py --stages plan,infer

# 之后单独跑过滤、对账和边界
python run_pipeline.py --stages filter,trace,boundary

# 强制重算过滤和边界
python run_pipeline.py --force filter,boundary

# 只对账
python run_pipeline.py --audit-only
```

---

## 管线阶段

| 阶段 | 脚本 | 作用 |
|---|---|---|
| `plan` | `pline/1_plan_tiles.py` | 扫描源图，选择面积最大的页，按 800 px / 20% 重叠切块，生成 task JSON |
| `infer` | `pline/2_infer_stomata.py` | YOLO11m-seg + HighRes Proto 推理，输出全图绝对坐标的 mask / bbox / confidence |
| `filter` | `pline/3_filter_noise.py` | 退化椭圆过滤 → 面积加权 NMS → 形态过滤 → 置信度 + 方向救援 → KNN；计算 Alpha Shape 边界、灰线救援和 1 mm² 网格 |
| `trace` | `pline/4_trace_lineage.py` | 只读溯源对账：filtered → task JSON → inference parquet → 源 TIFF |
| `boundary` | `pline/5_fit_boundary.py` | 写边界 JSON、面积和有效网格数，渲染检查图 |

各阶段通过配置哈希实现幂等：参数不变时已有结果会跳过；改动过滤/边界参数会自动触发对应阶段重算。

---

## 输出目录

默认输出到 `./pline_result/`：

```
pline_result/
├── tasks/                       # 每个源图一个 task JSON（切块坐标、指纹、状态）
├── inference/                   # 原始检出 parquet（mask、bbox、confidence）
├── filtered/                    # 过滤后 parquet + A_Filter_Summary.csv + A_Trace_Report.csv
├── boundary/
│   ├── *_mc.json                # 平滑边界、原始边界、面积、有效网格数
│   ├── _grayline/               # Alpha Shape 灰线、红线和 1 mm² 有效网格
│   ├── _viz/                    # 渲染检查图
│   └── A_MC_Summary.csv
├── manifests/                   # 每张图的处理状态和配置快照
└── logs/                        # 各阶段日志、完整性报告、postflight JSON
```

---

## 主要参数

参数集中在 `pline/config.py`：

| 字典 | 内容 |
|---|---|
| `DEFAULT_PLAN_PARAMS` | 切图尺寸、重叠比例 |
| `DEFAULT_INFER_PARAMS` | 模型路径、batch、重试次数、推理置信度 |
| `DEFAULT_FILTER_PARAMS` | NMS、形态、置信度、方向救援、KNN、物理标定、Alpha Shape |
| `DEFAULT_BOUNDARY_PARAMS` | 边界兜底参数和渲染缩放 |

关键参数：

- `MICRON = 0.48`：物理像素尺寸（µm/px），必须与成像标定一致
- `AREA_LO = 1656`：bbox 面积下限（px²），换分辨率后需按 `(0.48 / MICRON)²` 缩放
- `CONF_LO = 0.30`：置信度下限，低于它的点先判噪声，满足方向救援时再保留
- `KNN_K = 10`、`KNN_MULT = 2.0`：KNN 孤立点过滤
- `ALPHA_MM = 1.0`：Alpha Shape 半径（mm），决定边界饱满程度
- `VIZ_SCALE = 0.35`：渲染缩放，只影响出图大小和速度

注意：

- `filter` 和 `boundary` 的 `MICRON` 必须一致（自检会校验）
- 边界几何实际由阶段 3 计算；阶段 5 的 `ALPHA_MM` / `SMOOTH_SIGMA` 只在缺少灰线参数时兜底

环境变量（一般不用手动设置，入口会自动写入）：

```
PLINE_DATA_ROOT
PLINE_RAW_DIR
PLINE_RESULT_ROOT
PLINE_MODEL_PATH
PLINE_CONF_THRESHOLD
PLINE_BATCH_SIZE
PLINE_MAX_RETRIES
```

---

## 模型

仓库包含：

```
pline/yolo11m_hr_proto_best.pt
pline/vendor/attention_modules.py
```

- 模型：YOLO11m-seg + HighRes Proto，单类 `stomata`
- 输入切片：800 × 800
- 推理置信度：0.1
- `attention_modules.py` 是模型反序列化的运行时依赖，**不能删除**
- 默认 batch 为 4，适合 8 GB 显存；显存不足时：

```bash
PLINE_BATCH_SIZE=2 python run_pipeline.py --stages infer
```

如果要换模型，修改 `pline/config.py` 的 `DEFAULT_INFER_PARAMS["model_path"]`，或设置环境变量 `PLINE_MODEL_PATH`。

> 模型文件约 44 MB。GitHub 网页上传单文件上限约 25 MB，建议使用 git 命令行推送，或把权重放到 GitHub Release / Git LFS。

---

## 常见问题

**`pyvips` 导入失败**

先确认本机已安装 libvips，并能在当前 Python 环境中找到它。

**提示找不到 `attention_modules.py`**

恢复 `pline/vendor/attention_modules.py`，或设置 `PROTO_PLUGIN_DIR` 指向包含该文件的目录。

**提示找不到模型权重**

确认 `pline/yolo11m_hr_proto_best.pt` 存在，或设置 `PLINE_MODEL_PATH`。

**CUDA 显存不足**

把 `PLINE_BATCH_SIZE` 调小（如 2 或 1），或改用 CPU 运行。

**换了数据目录后旧结果对不上**

管线用源图绝对路径的 MD5 作为身份标识。数据移动或更换 `--data-root` 后，旧 task/结果会被视为另一张图。建议保持数据路径稳定，或使用新的 `--result-root`。

**某张图没有生成边界**

可能是过滤后有效点太少、点集退化，或 Alpha Shape 无法构成闭合多边形。查看 `boundary/A_MC_Summary.csv` 和 `logs/` 中的 `render_note` / 灰线记录。

---

## 附加工具

`pline/tools/` 下有两个可选工具，不属于主链路，不影响 `run_pipeline.py`。

### rotate_image.py

图片 180° 定向 + 水平拼接。直接修改文件末尾的 `__main__`：

```python
INPUT_ROOT = r"D:/your_data/shots"
ROTATE_FILES = ["02.png", r"Tip/05.png"]
RECURSIVE = True
OUTPUT_FILE = r""          # 空 = <INPUT_ROOT>/stitched.png
```

- 只旋转 `ROTATE_FILES` 中列出的图片；未列出的图片保持原样
- `ROTATE_FILES` 支持绝对路径、相对 `INPUT_ROOT` 的路径、唯一文件名
- `RECURSIVE=True` 时递归扫描子目录；`False` 只扫描第一层
- 默认输出 `<INPUT_ROOT>/stitched.png`
- 也可用命令行临时覆盖：`--folder`、`--rotate`、`--recursive` / `--no-recursive`、`--output`、`--overlap`、`--scale`

### vsi_to_pyramid_tif.py

把 VSI 导出的 PNG 转成金字塔 TIFF。直接修改 `__main__`：

```python
INPUT_ROOT = r"D:/your_data/png"
OUTPUT_ROOT = r""          # 空 = <输入同级>/<输入名>_Tiled
META_OUTPUT = r""          # 空 = <OUTPUT_ROOT>_meta
VSI_ROOT = r""             # 空 = 不扫描 VSI
```

- 输入是 VSI 导出的 PNG，不是直接解码 `.vsi`
- 默认生成 `<输入名>_Tiled` 影子目录，目录结构镜像输入，里面只有 TIF
- `META_OUTPUT` 留空时默认是 `<OUTPUT_ROOT>_meta`；如果 `OUTPUT_ROOT` 也为空，则自动跟随 `<输入名>_Tiled_meta`
- `--metadata-only` 只给已有 TIF 补 sidecar，不重新编码，元数据默认改为 `<输入名>_meta`
- `--sidecar-inline` 把 sidecar 放在 TIF 旁边，不单独建 `_meta`
- 先试跑一张：`--limit 1 --dry-run`
- 需要从 VSI 自动读取标定时，设置 `USE_VSI_CALIB = True` 或加 `--use-vsi-calibration`

两个工具都可以按需删除。

---

## 许可证

- 模型权重元数据标注为 **AGPL-3.0**（Ultralytics 许可）。分发模型或衍生作品时，请确认整体许可兼容性。
- 本仓库代码未附带单独的 LICENSE 文件；对外发布前请根据你的使用场景补充合适的许可证。

---

## 说明

本发布版本不包含原始图像、运行结果、日志或本地绝对路径。模型训练元数据中的本地路径已替换为通用值。
