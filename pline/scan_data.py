# -*- coding: utf-8 -*-
"""
scan_data.py — 数据目录结构扫描（只读，不跑管线）
====================================================
用法:
  python pline/scan_data.py [PATH]
  python run_pipeline.py --scan-data [PATH]

PATH 可以是数据根、0_Raw_Images_Tiled 本身、或它内部的任意子目录。
未给 PATH 时使用 PLINE_DATA_ROOT / config.DEFAULT_DATA_PATH。
脚本会自动定位数据根与原始图根，并按阶段 1 的归档规则汇总叶片和图像。
"""

import argparse
import os
import re
import sys

try:
    from . import config as cfg
except ImportError:
    import config as cfg

_LEAF_PATTERN = re.compile(r"Blade_No\.\d+", re.IGNORECASE)


def _emit(line=""):
    sys.stdout.buffer.write((line + "\n").encode("utf-8"))
    sys.stdout.flush()


def leaf_group(image_path, raw_dir):
    """返回 (分组名, 依据)，规则与 1_plan_tiles._find_leaf_root_folder 一致。"""
    parts = os.path.abspath(image_path).replace("\\", "/").split("/")
    for part in reversed(parts):
        if _LEAF_PATTERN.search(part):
            return part, "Blade_No"
    raw_base = os.path.abspath(raw_dir).replace("\\", "/").rstrip("/").split("/")[-1]
    for i, part in enumerate(parts):
        if part == raw_base and i + 1 < len(parts) - 1:
            return parts[i + 1], "第一级目录"
    return os.path.splitext(os.path.basename(image_path))[0], "文件名"


def _iter_images(raw_dir):
    found = []
    for root, _, files in os.walk(raw_dir):
        for f in files:
            if f.lower().endswith(cfg.IMAGE_EXTS):
                found.append(os.path.join(root, f))
    return sorted(found)


def collect(raw_dir):
    images = _iter_images(raw_dir)
    groups = {}
    for path in images:
        name, rule = leaf_group(path, raw_dir)
        entry = groups.setdefault(name, {"rule": rule, "images": []})
        entry["images"].append(path)
    return images, groups


def _group_root(group_name, images, raw_dir):
    """找到该分组对应的叶片目录，用于显示组内相对路径。"""
    norm = os.path.abspath(images[0]).replace("\\", "/")
    token = "/" + group_name + "/"
    idx = norm.rfind(token)
    if idx != -1:
        return norm[:idx + len(token) - 1].replace("/", os.sep)
    return raw_dir


def _rel_dir(path, group_root, raw_dir):
    rel = os.path.relpath(os.path.dirname(path), group_root)
    if rel == ".":
        return "(原始图根)" if os.path.normcase(group_root) == os.path.normcase(raw_dir) else "(叶根)"
    return rel.replace("\\", "/")


def scan_and_print(path):
    data_root, raw_dir = cfg.locate_layout(path)
    _emit("==== 数据目录扫描 ====")
    _emit("输入路径:   %s" % os.path.abspath(os.path.expanduser(path)))
    _emit("识别数据根: %s" % data_root)
    _emit("原始图根:   %s" % raw_dir)

    if not os.path.isdir(raw_dir):
        _emit("")
        _emit("[错误] 原始图根不存在: %s" % raw_dir)
        return 1

    images, groups = collect(raw_dir)
    _emit("")
    _emit("叶片分组: %d | 图像总数: %d" % (len(groups), len(images)))
    if not images:
        _emit("")
        _emit("[提示] 原始图根下没有找到 .vsi/.tif/.tiff。")
        _emit("第一级子目录:")
        for name in sorted(os.listdir(raw_dir)):
            if os.path.isdir(os.path.join(raw_dir, name)):
                _emit("  %s/" % name)
        return 0

    for name in sorted(groups):
        entry = groups[name]
        group_root = _group_root(name, entry["images"], raw_dir)
        _emit("")
        _emit("[%s]  %d 张  (分组依据: %s)" % (name, len(entry["images"]), entry["rule"]))
        by_dir = {}
        for img in entry["images"]:
            key = _rel_dir(img, group_root, raw_dir)
            by_dir[key] = by_dir.get(key, 0) + 1
        for rel in sorted(by_dir):
            _emit("    %-40s %d" % (rel, by_dir[rel]))

    file_grouped = [n for n, e in groups.items() if e["rule"] == "文件名"]
    if file_grouped:
        _emit("")
        _emit("[提示] %d 个分组是按文件名兜底（路径里没有 Blade_No.XX，"
              "也不在原始图根的第一级子目录下）。" % len(file_grouped))

    _emit("")
    _emit("建议命令:")
    expected_raw = os.path.join(data_root, cfg.RAW_SUBDIR)
    if os.path.normcase(raw_dir) == os.path.normcase(expected_raw):
        _emit('  python run_pipeline.py --data-root "%s"' % data_root)
    else:
        _emit('  python run_pipeline.py --raw-dir "%s"' % raw_dir)
    _emit('  python run_pipeline.py --scan-data "%s"   # 再次查看结构' % raw_dir)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="扫描数据目录结构（只读）")
    parser.add_argument("path", nargs="?", default="",
                        help="数据根 / 0_Raw_Images_Tiled / 其内部子目录")
    args = parser.parse_args(argv)
    path = args.path or os.environ.get("PLINE_DATA_ROOT") or cfg.DEFAULT_DATA_PATH
    if not path:
        _emit("[错误] 未指定路径，且 config.DEFAULT_DATA_PATH 为空。")
        return 2
    return scan_and_print(path)


if __name__ == "__main__":
    sys.exit(main())
