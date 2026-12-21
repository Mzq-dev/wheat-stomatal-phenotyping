# -*- coding: utf-8 -*-
"""
rotate_image.py — 文件夹图片 180° 定向 + 简单水平重叠拼接
=========================================================
功能:
  1. 输入一个文件夹，可递归扫描子目录中的所有图片；
  2. 只把 ROTATE_FILES / --rotate 中列出的图片旋转 180°，
     未列出的图片保持原样；
  3. 按相对路径自然排序后水平拼接。

用法:
  # 直接修改文件末尾的 INPUT_ROOT / ROTATE_FILES，然后运行
  python rotate_image.py

  # 或用命令行
  python rotate_image.py --folder DIR
  python rotate_image.py --folder DIR --rotate "02.png" "Tip/05.png"
  python rotate_image.py --folder DIR --recursive
  python rotate_image.py --folder DIR --no-recursive
  python rotate_image.py --folder DIR --output D:/data/stitched.png --overlap 0.1
  python rotate_image.py --folder DIR --scale 0.5

说明:
  - 旋转只支持 180°；
  - 不在 ROTATE_FILES / --rotate 里的图片不会旋转，即使存在 _rot180 副本；
  - ROTATE_FILES 可以填绝对路径、相对输入根的路径，或唯一的文件名；
  - 拼接顺序按相对路径自然排序；
  - 输出默认 <folder>/stitched.png。
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def natural_key(path, root=None):
    """按相对路径自然排序: img2 < img10."""
    if root is not None:
        try:
            name = path.relative_to(root).as_posix()
        except ValueError:
            name = path.name
    else:
        name = path.name
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", name)]


def is_image(path):
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def is_rotated(path):
    return path.stem.endswith("_rot180")


def rotated_path(path):
    return path.with_name(f"{path.stem}_rot180{path.suffix}")


def list_base_images(folder, exclude=None, recursive=False):
    """列出文件夹中的原图, 排除 _rot180 副本和输出文件."""
    exclude = {p.resolve() for p in (exclude or [])}
    files = []
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    for p in iterator:
        if not is_image(p) or is_rotated(p):
            continue
        if p.resolve() in exclude:
            continue
        # 避免把上一次的 stitched*.png 当成输入
        if p.stem.lower().startswith("stitched"):
            continue
        files.append(p)
    return sorted(files, key=lambda p: natural_key(p, root=folder))


def save_image(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        im.save(path, quality=95)
    else:
        im.save(path)


def rotate_one(path):
    """旋转 180° 并另存为 _rot180 副本, 原图不动."""
    im = Image.open(path)
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    out = rotated_path(path)
    save_image(im.transpose(Image.ROTATE_180), out)
    return out


def resolve_rotate_path(raw, root, recursive):
    """把旋转名单中的一项解析为绝对路径。

    支持:
      - 绝对路径
      - 相对输入根的路径（如 Tip/05.png）
      - 唯一的文件名（如 05.png）
    """
    p = Path(raw)
    if p.is_absolute():
        cand = p.resolve()
        if not cand.is_file():
            raise SystemExit(f"旋转图片不存在: {cand}")
        return cand

    cand = (root / p).resolve()
    if cand.is_file():
        return cand

    if len(p.parts) == 1:
        iterator = root.rglob(p.name) if recursive else root.iterdir()
        matches = [q.resolve() for q in iterator if q.is_file() and q.name == p.name]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise SystemExit(f"文件名不唯一，请填绝对路径或相对路径: {p.name}")
    raise SystemExit(f"找不到旋转图片: {raw}（相对于 {root}）")


def stitch_images(paths, overlap, scale, output):
    if len(paths) < 2:
        raise ValueError("至少需要 2 张图片才能拼接")

    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        if scale != 1.0:
            new_size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
            im = im.resize(new_size, Image.LANCZOS)
        imgs.append(im)
        print(f"  {p.name}: {im.width}x{im.height}")

    n = len(imgs)
    widths = [im.width for im in imgs]
    heights = [im.height for im in imgs]
    overlaps = [int(min(widths[i - 1], widths[i]) * overlap) for i in range(1, n)]
    total_w = sum(widths) - sum(overlaps)
    total_h = max(heights)

    print(f"  拼接: {n} 张, 画布 {total_w}x{total_h}, overlap={overlap}")
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    canvas.paste(imgs[0], (0, 0))

    x = 0
    prev = imgs[0]
    for i, curr in enumerate(imgs[1:], 1):
        ov = overlaps[i - 1]
        x_new = x + prev.width - ov

        # 先保存重叠区里的“前一张”内容, 再贴当前图
        region_h = min(prev.height, curr.height)
        if ov > 0 and region_h > 0:
            prev_region = canvas.crop((x_new, 0, x_new + ov, region_h))
            canvas.paste(curr, (x_new, 0))
            curr_region = curr.crop((0, 0, ov, region_h))
            a = np.asarray(prev_region, dtype=np.float32)
            b = np.asarray(curr_region, dtype=np.float32)
            alpha = np.linspace(0.0, 1.0, ov, dtype=np.float32)[None, :, None]
            blended = (a * (1.0 - alpha) + b * alpha).astype(np.uint8)
            canvas.paste(Image.fromarray(blended), (x_new, 0))
        else:
            canvas.paste(curr, (x_new, 0))

        x = x_new
        prev = curr

    save_image(canvas, output)
    print(f"  输出: {output}  ({canvas.width}x{canvas.height})")
    return output


def main(default_folder="", default_rotate=None, default_recursive=False, default_output=""):
    ap = argparse.ArgumentParser(description="文件夹图片 180° 定向 + 水平重叠拼接")
    ap.add_argument("--folder", default=default_folder,
                    help="输入图片文件夹；默认取文件末尾的 INPUT_ROOT")
    ap.add_argument("--rotate", nargs="+", default=None, metavar="PATH",
                    help="需要旋转 180° 的图片；不在列表中的图片不会旋转")
    ap.add_argument("--recursive", dest="recursive", action="store_true",
                    default=default_recursive, help="递归扫描子目录")
    ap.add_argument("--no-recursive", dest="recursive", action="store_false",
                    help="只扫描当前目录")
    ap.add_argument("--output", default=default_output or None,
                    help="输出路径, 默认 <folder>/stitched.png")
    ap.add_argument("--overlap", type=float, default=0.10, help="重叠比例, 默认 0.10")
    ap.add_argument("--scale", type=float, default=1.0, help="拼接前缩放, 默认 1.0")
    args = ap.parse_args()

    if not args.folder:
        raise SystemExit("请修改文件末尾的 INPUT_ROOT，或用 --folder 指定输入文件夹")
    folder = Path(args.folder).resolve()
    if not folder.is_dir():
        raise SystemExit(f"文件夹不存在: {folder}")

    if args.overlap < 0 or args.overlap >= 1:
        raise SystemExit("--overlap 必须在 [0, 1) 内")
    if args.scale <= 0:
        raise SystemExit("--scale 必须 > 0")

    rotate_args = default_rotate if args.rotate is None else args.rotate
    rotate_args = rotate_args or []
    rotate_paths = []
    for raw in rotate_args:
        p = resolve_rotate_path(raw, folder, args.recursive)
        if not is_image(p):
            raise SystemExit(f"不是支持的图片格式: {p}")
        if is_rotated(p):
            raise SystemExit(f"不要传入 _rot180 副本, 请传原图: {p}")
        if not p.is_relative_to(folder):
            raise SystemExit(f"旋转图片不在输入文件夹内: {p}")
        if not args.recursive and p.parent != folder:
            raise SystemExit(f"非递归模式下，旋转图片必须在输入目录第一层: {p}")
        rotate_paths.append(p)

    # 只旋转名单中的图片
    for p in rotate_paths:
        out = rotate_one(p)
        print(f"旋转 180°: {p.name} -> {out.name}")

    output = Path(args.output).resolve() if args.output else (folder / "stitched.png")
    bases = list_base_images(folder, exclude=[output, folder / "stitched.png"],
                             recursive=args.recursive)
    if not bases:
        raise SystemExit(f"文件夹内没有图片: {folder}")

    rotate_keys = {os.path.normcase(str(p.resolve())) for p in rotate_paths}
    use = []
    for b in bases:
        if os.path.normcase(str(b.resolve())) in rotate_keys:
            use.append(rotated_path(b))
            print(f"使用旋转副本: {rotated_path(b).name}")
        else:
            use.append(b)

    print("拼接顺序: " + ", ".join(str(p.relative_to(folder)) for p in bases))
    stitch_images(use, args.overlap, args.scale, output)


if __name__ == "__main__":
    # ============================================================
    # 运行配置：直接改这里
    # ============================================================
    # 下面都是示例占位符，改成你自己的路径和文件名即可
    INPUT_ROOT = r"D:/your_data/shots"       # 示例：改成你的图片根目录

    ROTATE_FILES = [
        "example.png",                        # 示例：改成要旋转的图片（唯一文件名）
        # r"Tip/example.png",                 # 也可以填相对 INPUT_ROOT 的路径
        # r"D:/your_data/shots/example.png",  # 也可以填绝对路径
    ]

    RECURSIVE = True                          # True = 递归扫描子目录
    OUTPUT_FILE = r""                         # 空 = <INPUT_ROOT>/stitched.png

    try:
        main(
            default_folder=INPUT_ROOT,
            default_rotate=ROTATE_FILES,
            default_recursive=RECURSIVE,
            default_output=OUTPUT_FILE,
        )
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)
