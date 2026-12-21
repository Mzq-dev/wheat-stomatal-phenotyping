# -*- coding: utf-8 -*-
"""
vsi_to_pyramid_tif.py — 从 VSI 导出的全分辨率 PNG 生成金字塔 TIFF
====================================================================

重要限制
--------
当前环境无法读取 VSI 的全分辨率数据：
  * pyvips 打开 .vsi 只能看到内嵌缩略图（约 512x167）；
  * 全分辨率在 stack1/frame_t_0.ets，文件头为 SIS/ETS 私有格式，
    pyvips / tifffile 均无法读取；
  * 机器上没有 OpenSlide / Bio-Formats / Olympus cellSens。
因此本脚本读取 VSI 已经导出的 `_raw.png`（管线实际使用的全分辨率图），
而不是直接解码 .vsi。

功能
----
1. 递归扫描输入父文件夹下的 PNG。
2. 在同级生成影子文件夹：<输入名>_Tiled，目录结构完全镜像，里面只有 TIF。
3. PNG → 金字塔 TIFF（tile + pyramid + deflate/lzw/jpeg）。
4. 默认把人工标定 DEFAULT_MICRON 写入 TIFF 的 XResolution / YResolution；
   可选从 VSI 读取标定（默认关闭）。
5. sidecar 和 manifest 放到 <影子>_meta，不污染影子图片树。

用法
----
  # 直接修改文件末尾的 INPUT_ROOT / OUTPUT_ROOT，然后运行：
  python vsi_to_pyramid_tif.py

  # 命令行参数也可以临时覆盖文件末尾的默认值：
  python vsi_to_pyramid_tif.py --input "D:/your_data/0_Raw_Images"

  # 输出目录留空时，默认在同级生成影子目录 <输入名>_Tiled
  python vsi_to_pyramid_tif.py --input "D:/your_data/0_Raw_Images" --output "D:/your_data/0_Raw_Images_Tiled"

  # 先试跑 1 张
  python vsi_to_pyramid_tif.py --limit 1 --dry-run

  # 显式启用 VSI 自动读取（默认关闭）
  python vsi_to_pyramid_tif.py --use-vsi-calibration

  # 已有 TIFF 只补 sidecar（不重编码）
  python vsi_to_pyramid_tif.py --metadata-only

注意
----
* 默认使用人工标定 MICRON（0.48 µm/px）；VSI 自动读取默认关闭。
* TIFF/PNG 的 DPI/xres 不作为标定依据。
* 大图转换很慢（单张可能数分钟），输出体积与 PNG 同量级。先用 --limit 1 试。
"""

import argparse
import csv
import json
import os
import re
import shutil
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

import pyvips


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def extract_shot(name):
    """从文件名中取最后的 3-4 位数字作为 shot 号。"""
    toks = re.findall(r"\d+", name)
    for t in reversed(toks):
        if len(t) in (3, 4):
            return t
    return None


def find_vsi_and_report(src, vsi_index=None):
    """尝试找 PNG 同级的 VSI 和导出报告；只用于溯源记录，不用于标定。"""
    stem = src.parent.name
    vsi = src.parent.parent / (stem + ".vsi")
    if not vsi.exists() and vsi_index:
        shot = extract_shot(src.name)
        candidates = vsi_index.get(shot, [])
        if candidates:
            vsi = candidates[0]
    if not vsi.exists():
        return None, None, None
    report_dir = vsi.with_suffix("")
    reports = sorted(report_dir.glob("SUCCESS_*.txt")) if report_dir.is_dir() else []
    report = reports[0] if reports else None
    dpi = None
    if report:
        raw = report.read_bytes()
        text = None
        for enc in ("utf-16", "utf-8", "gbk"):
            try:
                text = raw.decode(enc)
                break
            except Exception:
                continue
        if text:
            m = re.search(r"Resolution DPI:\s*['\"]?([0-9.]+)", text)
            if m:
                dpi = float(m.group(1))
    return vsi, report, dpi


def read_vsi_calibration(vsi_path):
    """
    从 VSI 二进制中尽力提取像素物理尺寸（µm/px）和原点。
    经验规律：文档属性块中，原点 X/Y（两个大 double）后面 32-64 字节
    是一对相等的像素尺寸 double（当前数据为 0.48/0.48）。
    这是 cellSens 私有序列化格式的启发式解析，失败时返回 None。
    """
    if not vsi_path:
        return None
    try:
        data = Path(vsi_path).read_bytes()
    except Exception:
        return None

    best = None
    for off in range(0, len(data) - 16):
        try:
            a = struct.unpack_from("<d", data, off)[0]
            b = struct.unpack_from("<d", data, off + 8)[0]
        except Exception:
            continue
        if not (0.01 <= a <= 100.0) or abs(a - b) > 1e-9:
            continue

        large = []
        for q in range(max(0, off - 160), min(len(data) - 8, off + 96)):
            v = struct.unpack_from("<d", data, q)[0]
            if 100.0 <= v <= 1e7:
                large.append((q - off, v))
        if len(large) < 2:
            continue
        before = [(d, v) for d, v in large if d < 0]
        if len(before) < 2:
            continue
        # 距离最近的两个原点值（按偏移排序，通常是 X、Y）
        before = sorted(before, key=lambda x: abs(x[0]))[:2]
        before = sorted(before, key=lambda x: x[0])
        dmin = min(abs(d) for d, _ in before)
        if best is None or dmin < best["dmin"]:
            best = {
                "dmin": dmin,
                "offset": off,
                "micron_per_px": (a + b) / 2.0,
                "origin_x_um": before[0][1],
                "origin_y_um": before[1][1],
            }

    if best is None:
        return None
    best.pop("dmin", None)
    best["method"] = "vsi_binary_heuristic"
    return best


def collect_inputs(input_path, pattern, min_mb):
    p = Path(input_path)
    if p.is_file():
        return [p]
    files = []
    for f in sorted(p.rglob(pattern)):
        if not f.is_file():
            continue
        if f.stat().st_size < min_mb * 1024 * 1024:
            continue
        files.append(f)
    return files


def output_for(src, input_root, output_root):
    if input_root.is_file():
        return output_root / (src.stem + ".tif")
    rel = src.relative_to(input_root)
    return output_root / rel.with_suffix(".tif")


def sidecar_for(src, input_root, out, meta_root):
    if input_root.is_file():
        rel = Path(out.name)
    else:
        rel = src.relative_to(input_root).with_suffix(".tif")
    return meta_root / rel.parent / (rel.name + ".meta.json")


def ensure_3band(im, warn):
    if im.bands == 3:
        return im
    if im.bands == 4:
        warn.append(f"4 波段，取前 3 波段")
        return im[:3]
    if im.bands == 1:
        warn.append(f"单波段，复制为 3 波段")
        return im.bandjoin([im, im, im])
    if im.bands == 2:
        warn.append(f"2 波段，取第 1 波段并复制为 3 波段")
        g = im[0]
        return g.bandjoin([g, g, g])
    warn.append(f"{im.bands} 波段，取前 3 波段")
    return im[:3]


def save_pyramid(src, out, micron, compression, tile, bigtiff, overwrite, dry_run, use_vsi_calib=True, vsi_index=None, sidecar_path=None):
    vsi, report, reported_dpi = find_vsi_and_report(src, vsi_index)
    calib = read_vsi_calibration(vsi) if (vsi and use_vsi_calib) else None
    if calib:
        micron = calib["micron_per_px"]
    px_per_mm = 1000.0 / micron

    if out.exists() and not overwrite:
        return "skip", f"已存在: {out}", None

    if dry_run:
        im = pyvips.Image.new_from_file(str(src), access="random")
        info = {
            "source": str(src),
            "output": str(out),
            "width": im.width,
            "height": im.height,
            "bands": im.bands,
            "format": im.format,
            "micron_per_px": micron,
            "pixels_per_mm": round(px_per_mm, 6),
            "calibration_source": "vsi_binary_heuristic" if calib else "manual",
            "vsi_calibration": calib,
        }
        del im
        return "dry-run", f"{info['width']}x{info['height']}, {micron:.4f} um/px", info

    out.parent.mkdir(parents=True, exist_ok=True)
    sidecar = Path(sidecar_path) if sidecar_path else out.with_suffix(out.suffix + ".meta.json")
    sidecar.parent.mkdir(parents=True, exist_ok=True)

    warn = []
    t0 = time.time()
    im = pyvips.Image.new_from_file(str(src), access="sequential")
    width, height, bands, fmt = im.width, im.height, im.bands, im.format
    im = ensure_3band(im, warn)
    if im.format != "uchar":
        warn.append(f"源格式 {fmt} → uchar")
        im = im.cast("uchar")

    last_err = None
    for access in ("sequential", "random"):
        try:
            if access == "random":
                del im
                im = pyvips.Image.new_from_file(str(src), access="random")
                im = ensure_3band(im, warn)
                if im.format != "uchar":
                    im = im.cast("uchar")
            im.tiffsave(
                str(out),
                tile=True,
                tile_width=tile,
                tile_height=tile,
                pyramid=True,
                compression=compression,
                bigtiff=bigtiff,
                xres=px_per_mm,
                yres=px_per_mm,
            )
            last_err = None
            break
        except Exception as e:
            last_err = e
            if out.exists():
                try:
                    os.remove(out)
                except Exception:
                    pass
    del im

    if last_err is not None:
        return "fail", f"tiffsave 失败: {last_err}", None

    # 回读校验
    try:
        v = pyvips.Image.new_from_file(str(out))
        n_pages = v.get("n-pages") if "n-pages" in v.get_fields() else 1
        xres = v.get("xres") if "xres" in v.get_fields() else None
        ok = (v.width == width and v.height == height
              and xres is not None and abs(float(xres) - px_per_mm) < 0.1)
        elapsed = round(time.time() - t0, 1)
        meta = {
            "source_image": str(src),
            "source_vsi": str(vsi) if vsi else None,
            "export_report": str(report) if report else None,
            "reported_dpi": reported_dpi,
            "reported_dpi_note": "仅记录，不用于标定；导出报告 DPI 与气孔尺寸不一致",
            "vsi_calibration": calib,
            "output_tif": str(out),
            "width": width,
            "height": height,
            "bands": bands,
            "source_format": fmt,
            "pyramid_pages": int(n_pages),
            "micron_per_px": micron,
            "pixels_per_mm": round(px_per_mm, 6),
            "tif_xres_px_per_mm": float(xres) if xres is not None else None,
            "tif_resolution_ok": bool(ok),
            "compression": compression,
            "tile_size": tile,
            "bigtiff": bool(bigtiff),
            "calibration_source": "vsi_binary_heuristic" if calib else "manual",
            "calibration_note": "VSI 文档属性块提取；PNG/TIFF 的 DPI/xres 不作为标定依据",
            "warnings": warn,
            "created_at": now_str(),
            "elapsed_s": elapsed,
        }
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        del v
        if not ok:
            return "warn", f"已写出，但校验未通过（见 {sidecar}）", meta
        return "done", f"{elapsed}s, {micron:.4f} um/px", meta
    except Exception as e:
        return "fail", f"回读校验失败: {e}", None


def metadata_only(src, out, micron, dry_run=False, sidecar_path=None):
    """已有 TIFF：只读尺寸并写 sidecar，不修改/重编码 TIFF。"""
    sidecar = Path(sidecar_path) if sidecar_path else out.with_suffix(out.suffix + ".meta.json")
    if not dry_run:
        sidecar.parent.mkdir(parents=True, exist_ok=True)
    try:
        v = pyvips.Image.new_from_file(str(src), access="random")
        n_pages = v.get("n-pages") if "n-pages" in v.get_fields() else 1
        xres = v.get("xres") if "xres" in v.get_fields() else None
        meta = {
            "source_image": str(src),
            "output_tif": str(src),
            "width": v.width,
            "height": v.height,
            "bands": v.bands,
            "format": v.format,
            "pyramid_pages": int(n_pages),
            "micron_per_px": micron,
            "pixels_per_mm": round(1000.0 / micron, 6),
            "tif_xres_px_per_mm": float(xres) if xres is not None else None,
            "tif_resolution_ok": (xres is not None and abs(float(xres) - 1000.0 / micron) < 0.1),
            "calibration_source": "manual",
            "calibration_note": "TIFF/PNG/VSI 的 DPI/xres 不可信；0.48 µm/px 为人工标定值",
            "created_at": now_str(),
        }
        del v
        if dry_run:
            return "dry-run", f"{meta['width']}x{meta['height']}", meta
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return "done", "", meta
    except Exception as e:
        return "fail", str(e), None


def main(default_input="", default_output="", default_meta_output="",
         default_vsi_root="", default_use_vsi_calib=False, default_micron=0.48):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="递归扫描 PNG → 影子目录金字塔 TIFF + 标定 sidecar")
    ap.add_argument("--input", default=default_input,
                    help=f"输入父文件夹，必须是绝对路径（默认 {default_input or '未设置'}）")
    ap.add_argument("--output", default=default_output or None,
                    help="影子根目录；默认 <输入同级>/<输入名>_Tiled")
    ap.add_argument("--meta-output", default=default_meta_output or None,
                    help="sidecar/manifest 根目录；空 = <影子>_meta（影子目录由 --output 或 INPUT_ROOT 自动推导）")
    ap.add_argument("--sidecar-inline", action="store_true",
                    help="sidecar 放在 TIF 旁边，而不是 _meta 树")
    ap.add_argument("--micron", type=float, default=default_micron,
                    help=f"人工标定像素尺寸，单位 um/px（默认 {default_micron}）")
    ap.add_argument("--use-vsi-calibration", action="store_true", default=default_use_vsi_calib,
                    help="启用 VSI 自动读取标定；默认关闭，优先使用 --micron")
    ap.add_argument("--vsi-root", default=default_vsi_root,
                    help=f"VSI 根目录（默认 {default_vsi_root or '空'}）；仅在启用 VSI 标定或需要记录 source_vsi 时设置")
    ap.add_argument("--pattern", default="*.png", help="目录扫描模式（默认 *.png）")
    ap.add_argument("--min-mb", type=float, default=50, help="跳过小于该大小的文件（MB，默认 50）")
    ap.add_argument("--exclude", default="", help="逗号分隔的路径片段；匹配则跳过，例如 'exclude_dir'")
    ap.add_argument("--compression", default="deflate", choices=["deflate", "lzw", "jpeg", "webp", "zstd"])
    ap.add_argument("--tile-size", type=int, default=512)
    ap.add_argument("--no-bigtiff", action="store_true", help="关闭 BigTIFF（默认开启）")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--metadata-only", action="store_true", help="只给已有 TIFF 写 sidecar，不转换")
    args = ap.parse_args()

    if not args.input:
        sys.exit("请修改文件末尾的 INPUT_ROOT，或用 --input 指定输入父文件夹")
    if not Path(args.input).is_absolute():
        sys.exit("INPUT_ROOT / --input 必须是绝对路径，例如 D:/your_data/0_Raw_Images")
    input_root = Path(args.input).resolve()
    if not input_root.exists():
        sys.exit(f"输入不存在: {input_root}")

    if args.output:
        output_root = Path(args.output).resolve()
    elif input_root.is_file():
        output_root = input_root.parent / (input_root.stem + "_Tiled")
    else:
        output_root = input_root.parent / (input_root.name + "_Tiled")
    if args.meta_output:
        meta_root = Path(args.meta_output).resolve()
    elif args.metadata_only:
        if input_root.is_file():
            meta_root = input_root.parent / (input_root.stem + "_meta")
        else:
            meta_root = Path(str(input_root) + "_meta")
    elif args.sidecar_inline:
        meta_root = output_root
    else:
        meta_root = Path(str(output_root) + "_meta")

    if output_root == input_root:
        sys.exit("影子目录不能等于输入目录")

    pattern = "*.tif" if args.metadata_only and args.pattern == "*.png" else args.pattern
    files = collect_inputs(input_root, pattern, args.min_mb)
    excludes = [x.strip() for x in args.exclude.split(",") if x.strip()]
    if excludes:
        files = [f for f in files if not any(x in str(f) for x in excludes)]
    if args.limit:
        files = files[: args.limit]
    if not files:
        sys.exit("没有找到输入文件")

    vsi_index = {}
    if args.vsi_root:
        for vp in sorted(Path(args.vsi_root).rglob("*.vsi")):
            shot = extract_shot(vp.name)
            if shot:
                vsi_index.setdefault(shot, []).append(vp)
        print(f"VSI 索引: {len(vsi_index)} 个 shot")

    total_gb = sum(f.stat().st_size for f in files) / 1e9
    probe = meta_root if args.metadata_only else output_root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / 1e9
    print(f"输入父文件夹: {input_root}")
    if not args.metadata_only:
        print(f"影子图片目录: {output_root}")
    print(f"元数据目录:   {meta_root}")
    print(f"输入文件: {len(files)} 个，合计 {total_gb:.2f} GB，剩余空间 {free_gb:.2f} GB")
    if not args.dry_run and not args.metadata_only and free_gb < total_gb * 1.2:
        print("警告: 剩余空间可能不足（输出与输入同量级），建议先 --limit 1 测试")

    if not args.dry_run:
        if not args.metadata_only:
            output_root.mkdir(parents=True, exist_ok=True)
        meta_root.mkdir(parents=True, exist_ok=True)
    manifest_path = meta_root / "conversion_manifest.csv"
    rows = []
    counts = {"done": 0, "skip": 0, "fail": 0, "warn": 0, "dry-run": 0}

    for i, src in enumerate(files, 1):
        out = output_for(src, input_root, output_root)
        if args.sidecar_inline:
            if args.metadata_only:
                sidecar = src.with_suffix(src.suffix + ".meta.json")
            else:
                sidecar = out.with_suffix(out.suffix + ".meta.json")
        else:
            sidecar = sidecar_for(src, input_root, out, meta_root)
        print(f"[{i}/{len(files)}] {src}")
        if not args.metadata_only:
            print(f"    → {out}")
        if args.metadata_only:
            status, note, meta = metadata_only(
                src, out, args.micron, args.dry_run, sidecar_path=sidecar)
        else:
            status, note, meta = save_pyramid(
                src, out, args.micron, args.compression, args.tile_size,
                not args.no_bigtiff, args.overwrite, args.dry_run,
                use_vsi_calib=args.use_vsi_calibration, vsi_index=vsi_index,
                sidecar_path=sidecar,
            )
        counts[status] = counts.get(status, 0) + 1
        if meta:
            eff = meta.get("micron_per_px", args.micron)
            rows.append({
                "source": str(src),
                "output": str(src if args.metadata_only else out),
                "sidecar": str(sidecar),
                "status": status,
                "width": meta.get("width"),
                "height": meta.get("height"),
                "micron_per_px": eff,
                "pixels_per_mm": round(1000.0 / eff, 6),
                "pyramid_pages": meta.get("pyramid_pages"),
            })
            vc = meta.get("vsi_calibration")
            if vc and abs(vc["micron_per_px"] - args.micron) > 0.01:
                print(f"    [标定] VSI={vc['micron_per_px']:.4f} um/px, "
                      f"origin=({vc.get('origin_x_um')}, {vc.get('origin_y_um')}) um")
        print(f"    {status} {note}")

    if rows and not args.dry_run:
        with open(manifest_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"汇总: {manifest_path}")
    print("统计:", ", ".join(f"{k}={v}" for k, v in counts.items() if v))
    if counts.get("fail"):
        sys.exit(1)


if __name__ == "__main__":
    # ============================================================
    # 运行配置：直接改这里
    # ============================================================
    # 发布到公共仓库时请保留为空或占位符，不要写自己的本地路径
    INPUT_ROOT = r""                  # 输入父文件夹，绝对路径，例如 r"D:/your_data/0_Raw_Images"
    OUTPUT_ROOT = r""                 # 影子输出根目录；空 = <输入同级>/<输入名>_Tiled
    META_OUTPUT = r""                 # 空 = <OUTPUT_ROOT>_meta；OUTPUT_ROOT 也为空时自动跟随 <输入名>_Tiled_meta
    VSI_ROOT = r""                    # VSI 根目录；空 = 不扫描 VSI
    USE_VSI_CALIB = False             # False = 只用人工标定 MICRON
    MICRON = 0.48                     # 人工标定像素尺寸（µm/px）

    main(
        default_input=INPUT_ROOT,
        default_output=OUTPUT_ROOT,
        default_meta_output=META_OUTPUT,
        default_vsi_root=VSI_ROOT,
        default_use_vsi_calib=USE_VSI_CALIB,
        default_micron=MICRON,
    )
