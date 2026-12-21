# -*- coding: utf-8 -*-
"""
fit_boundary.py — Alpha Shape边界 + 蒙特卡洛1mm²网格可视化
============================================================
读 pline_result/filtered/*.parquet, 每源图:
  1. Delaunay三角剖分 → 外接圆半径<alpha筛选 → 边界边提取 → 均匀滤波平滑
  2. 1mm²网格 gating (Alpha Shape边界 point-in-polygon)
  3. OpenCV渲染: 绿框(气孔) + 蓝网格(有效1mm²) + 红边界 + 面积标注
输出 pline_result/boundary/ : mc.json + mc.jpg + A_MC_Summary.csv
"""

import json, numpy as np, pandas as pd, os, gc, logging, cv2, pyvips, torch, hashlib, sys
from scipy.spatial import Delaunay, QhullError
from scipy.ndimage import uniform_filter1d
from scipy.interpolate import interp1d
from matplotlib.path import Path as MplPath
from torchvision.ops import nms as torch_nms
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from tqdm import tqdm
try:
    from .pipeline_naming import (FILTERED_DIR, BOUNDARY_DIR, MC_SUMMARY_CSV,
                                  boundary_json_name, mc_viz_name, ensure_dirs,
                                  find_task_json_for_filtered, get_task_meta, find_source_tiff, term,
                                  extract_filtered_md5, find_task_jsons_by_md5,
                                  update_manifest, read_manifest, manifest_status,
                                  setup_run_log, verify_all_sources,
                                  RAW_DIR)
    from .config import DEFAULT_BOUNDARY_PARAMS
except ImportError:
    from pipeline_naming import (FILTERED_DIR, BOUNDARY_DIR, MC_SUMMARY_CSV,
                                  boundary_json_name, mc_viz_name, ensure_dirs,
                                  find_task_json_for_filtered, get_task_meta, find_source_tiff, term,
                                  extract_filtered_md5, find_task_jsons_by_md5,
                                  update_manifest, read_manifest, manifest_status,
                                  setup_run_log, verify_all_sources,
                                  RAW_DIR)
    from config import DEFAULT_BOUNDARY_PARAMS

def build_stage5_config(params):
    """生成阶段5配置快照和稳定 hash。"""
    cfg = {k: params[k] for k in ("ALPHA_MM", "SMOOTH_SIGMA", "MICRON", "VIZ_SCALE")}
    cfg_hash = hashlib.md5(
        json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return cfg, cfg_hash


def _write_jpeg(path, image, quality=95):
    """cv2.imwrite 在非 ASCII 路径下可能静默失败; 这里显式编码后写字节。"""
    ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        logging.error(f"JPEG 编码失败: {path}")
        return False
    try:
        with open(path, 'wb') as f:
            f.write(buf.tobytes())
    except Exception as e:
        logging.error(f"JPEG 写入失败 {path}: {e}")
        return False
    return os.path.exists(path) and os.path.getsize(path) > 0


def extract_boundary_and_mc(clean_pts, alpha_mm, micron, smooth_sigma, shrink_factor=0.95, logger=None):
    alpha_px = alpha_mm * (1000/micron)
    px_per_mm = 1000 / micron
    if len(clean_pts) < 3:
        if logger: logger.warning("[boundary] 跳过: 点数 < 3, 无法构建Delaunay三角剖分")
        return None, None, 0.0, 0, []

    try:
        tri = Delaunay(clean_pts)
    except QhullError as e:
        if logger: logger.warning(f"[boundary] 跳过: Delaunay三角剖分失败 (QhullError: {e}), 可能是点集共线或退化")
        return None, None, 0.0, 0, []
    s = tri.simplices; tp = tri.points
    a = tp[s[:,0]]; b = tp[s[:,1]]; c = tp[s[:,2]]
    cross = np.abs((b[:,0]-a[:,0])*(c[:,1]-a[:,1]) - (b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
    at = cross/2.0
    with np.errstate(divide='ignore'):
        cr = np.where(at>1e-12,
                      np.linalg.norm(b-a,axis=1)*np.linalg.norm(c-b,axis=1)*np.linalg.norm(a-c,axis=1)/(4*at), np.inf)
    kt = cr < alpha_px
    if kt.sum() < 3:
        if logger: logger.warning("[boundary] 跳过: 有效三角形 < 3 (alpha太小 或 点集过于稀疏)")
        return None, None, 0.0, 0, []

    ec = {}
    for si in s[kt]:
        for e in [(si[0],si[1]),(si[1],si[2]),(si[2],si[0])]:
            k = tuple(sorted(e)); ec[k] = ec.get(k,0)+1
    be = [k for k,v in ec.items() if v==1]
    if len(be) < 3:
        if logger: logger.warning("[boundary] 跳过: 边界边 < 3, 无法构成闭合多边形")
        return None, None, 0.0, 0, []

    adj = {}
    for ea,eb in be: adj.setdefault(ea,[]).append(eb); adj.setdefault(eb,[]).append(ea)
    ring = [be[0][0],be[0][1]]; visited = {tuple(sorted(be[0]))}
    for _ in range(len(be)):
        last = ring[-1]; found = False
        for nb in adj.get(last,[]):
            ek = tuple(sorted((last,nb)))
            if ek not in visited: visited.add(ek); ring.append(nb); found=True; break
        if not found: break
    raw_poly = tp[np.array(ring)]
    if len(raw_poly) < smooth_sigma * 6:
        if logger: logger.warning(f"[boundary] 跳过: 原始多边形点数过少 ({len(raw_poly)}), 无法平滑")
        return None, None, 0.0, 0, []

    n = len(raw_poly); sigma = smooth_sigma; pad = sigma*3
    padded = np.vstack([raw_poly[-pad:],raw_poly,raw_poly[:pad]])
    w = sigma*2+1
    sx = uniform_filter1d(padded[:,0],w,mode='wrap')
    sy = uniform_filter1d(padded[:,1],w,mode='wrap')
    smoothed = np.column_stack([sx[pad:-pad],sy[pad:-pad]])
    t_orig = np.linspace(0,1,n+1)
    xr = np.append(smoothed[:,0],smoothed[0,0]); yr = np.append(smoothed[:,1],smoothed[0,1])
    t_new = np.linspace(0,1,201)[:-1]
    smooth_poly = np.column_stack([interp1d(t_orig,xr,kind='linear')(t_new),
                                    interp1d(t_orig,yr,kind='linear')(t_new)])

    # 内缩5% → centroid方向收缩
    cx_c, cy_c = smooth_poly[:,0].mean(), smooth_poly[:,1].mean()
    shrunk_poly = np.column_stack([
        cx_c + (smooth_poly[:,0] - cx_c) * shrink_factor,
        cy_c + (smooth_poly[:,1] - cy_c) * shrink_factor,
    ])
    area_mm2 = 0.5*abs(np.dot(shrunk_poly[:,0],np.roll(shrunk_poly[:,1],-1))
                     - np.dot(np.roll(shrunk_poly[:,0],-1),shrunk_poly[:,1])) / px_per_mm**2

    # 蒙特卡洛 1mm^2 网格 — 四角全部在边界内才算有效
    pixel_per_mm = px_per_mm; half = pixel_per_mm/2; padding = pixel_per_mm
    x_grid = np.arange(clean_pts[:,0].min()-padding, clean_pts[:,0].max()+padding, pixel_per_mm)
    y_grid = np.arange(clean_pts[:,1].min()-padding, clean_pts[:,1].max()+padding, pixel_per_mm)
    gx, gy = np.meshgrid(x_grid+half, y_grid+half)
    boundary_path = MplPath(shrunk_poly)
    dx = np.array([-half, half,  half, -half])
    dy = np.array([-half, -half, half,  half])
    centers = np.column_stack([gx.ravel(), gy.ravel()])
    valid_rects = []
    for cx_val, cy_val in centers:
        corners = np.column_stack([cx_val + dx, cy_val + dy])
        if boundary_path.contains_points(corners).all():
            valid_rects.append([cx_val-half, cy_val-half, cx_val+half, cy_val+half])
    valid_count = len(valid_rects)
    return raw_poly, shrunk_poly, area_mm2, valid_count, valid_rects

def generate_full_grid(img_w, img_h, grid_mm=1.0, px_per_mm=1000/0.48):
    """全图1mm²网格, 数字编号 1,2,3..."""
    pixel_per_mm = px_per_mm; half = pixel_per_mm/2
    x_grid = np.arange(0, img_w, pixel_per_mm)
    y_grid = np.arange(0, img_h, pixel_per_mm)
    cells = []
    idx = 1
    for ri, y in enumerate(y_grid):
        for ci, x in enumerate(x_grid):
            x1, y1 = int(x), int(y)
            x2, y2 = int(min(x + pixel_per_mm, img_w)), int(min(y + pixel_per_mm, img_h))
            cells.append({
                "grid_id": str(idx),
                "num": idx,
                "row": ri, "col": ci,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cx_px": float(x + half), "cy_px": float(y + half),
            })
            idx += 1
    return cells

def assign_points_to_grid(pts, cells):
    """每个点归属于哪个网格, 返回 grid_id 列表"""
    import bisect
    x_starts = sorted(set(c["x1"] for c in cells))
    y_starts = sorted(set(c["y1"] for c in cells))
    # 用字典加速: (x1,y1) -> grid_id
    id_map = {}
    for c in cells:
        id_map[(c["x1"], c["y1"])] = c["grid_id"]
    ids = []
    for px, py in pts:
        # 二分找格子
        xi = bisect.bisect_right(x_starts, px) - 1
        yi = bisect.bisect_right(y_starts, py) - 1
        if 0 <= xi < len(x_starts) and 0 <= yi < len(y_starts):
            key = (x_starts[xi], y_starts[yi])
            ids.append(id_map.get(key, "out_of_bounds"))
        else:
            ids.append("out_of_bounds")
    return ids

def render_full_grid(tiff_path, bboxes, confs, stage, cells, raw_poly, smooth_poly,
                     area_mm2, out_path, best_page=0, viz_scale=0.35, px_per_mm=1000/0.48):
    """渲染全图网格 + 数字编号 + 阶段颜色
       stage: 0=存活(绿) 3=conf杀(红) 4=象限杀(蓝) 5=KNN杀(紫)"""
    COLOR_MAP = {0:(0,255,0), 3:(0,0,255), 4:(255,0,0), 5:(255,0,255)}  # BGR
    VIZ_SCALE = viz_scale
    try:
        # 字体大小 = 网格缩放后尺寸的 1/3
        cell_px_scaled = px_per_mm * viz_scale
        font_scale = (cell_px_scaled / 3) / 25  # FONT_HERSHEY_DUPLEX: height ≈ scale × 25px
        vips_img = pyvips.Image.new_from_file(tiff_path, page=best_page, access='sequential')
        thumb = vips_img.resize(VIZ_SCALE, kernel='lanczos3')
        mem = np.ndarray(buffer=thumb.write_to_memory(), dtype=np.uint8,
                         shape=[thumb.height, thumb.width, thumb.bands])
        canvas = cv2.cvtColor(mem[:,:,:3], cv2.COLOR_RGB2BGR) if thumb.bands>=3 \
                 else cv2.cvtColor(mem, cv2.COLOR_GRAY2BGR)

        # 全图网格线 + 数字编号
        for c in cells:
            x1=int(c["x1"]*VIZ_SCALE); y1=int(c["y1"]*VIZ_SCALE)
            x2=int(c["x2"]*VIZ_SCALE); y2=int(c["y2"]*VIZ_SCALE)
            cv2.rectangle(canvas, (x1,y1), (x2,y2), (255,128,0), 1, cv2.LINE_AA)
            tx, ty = int(c["cx_px"]*VIZ_SCALE), int(c["cy_px"]*VIZ_SCALE)
            # 数字居中, 大小=网格1/3
            label = str(c["num"])
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, font_scale, 2)
            cv2.putText(canvas, label, (tx - tw//2, ty + th//2),
                        cv2.FONT_HERSHEY_DUPLEX, font_scale, (0, 165, 255), 2, cv2.LINE_AA)

        # 按阶段着色: 绿=存活 红=conf杀 蓝=象限杀 (KNN杀不显示)
        for i in range(len(bboxes)):
            if stage[i] in (3, 5):
                continue
            x1=int(bboxes[i,0]*VIZ_SCALE); y1=int(bboxes[i,1]*VIZ_SCALE)
            x2=int(bboxes[i,2]*VIZ_SCALE); y2=int(bboxes[i,3]*VIZ_SCALE)
            color = COLOR_MAP.get(stage[i], (0,255,0))
            cv2.rectangle(canvas, (x1,y1), (x2,y2), color, 1, cv2.LINE_AA)
            if confs is not None and i < len(confs):
                cv2.putText(canvas, f'{confs[i]:.2f}', (x1, max(0, y1-2)),
                            cv2.FONT_HERSHEY_DUPLEX, 0.45, color, 1, cv2.LINE_AA)

        if raw_poly is not None and len(raw_poly)>0:
            cv2.polylines(canvas, [(raw_poly*VIZ_SCALE).astype(np.int32)], True, (128,128,128), 1, cv2.LINE_AA)
        if smooth_poly is not None and len(smooth_poly)>0:
            cv2.polylines(canvas, [(smooth_poly*VIZ_SCALE).astype(np.int32)], True, (0,0,255), 3, cv2.LINE_AA)

        n_green = (stage==0).sum(); n_red = (stage==3).sum(); n_blue = (stage==4).sum(); n_purple = (stage==5).sum()
        txt = f'Grid:{len(cells)} Area:{area_mm2:.1f}mm2 | Green:{n_green} Red(S3):{n_red} Blue(S4):{n_blue} Purple(S5):{n_purple}'
        (tw,th),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
        cv2.rectangle(canvas, (canvas.shape[1]-tw-25,10), (canvas.shape[1]-5,th+25), (0,0,0), -1)
        cv2.putText(canvas, txt, (canvas.shape[1]-tw-15,th+15),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,255,255), 2, cv2.LINE_AA)
        return _write_jpeg(out_path, canvas, 95)
    except Exception as e:
        logging.error(f"渲染失败 {out_path}: {e}"); return False

def render_mc(tiff_path, bboxes, confs, stage, raw_poly, smooth_poly, valid_rects, valid_count,
              area_mm2, out_path, best_page=0, viz_scale=0.35):
    COLOR_MAP = {0:(0,255,0), 3:(0,0,255), 4:(255,0,0), 5:(255,0,255)}  # BGR
    VIZ_SCALE = viz_scale
    try:
        vips_img = pyvips.Image.new_from_file(tiff_path, page=best_page, access='sequential')
        thumb = vips_img.resize(VIZ_SCALE, kernel='lanczos3')
        mem = np.ndarray(buffer=thumb.write_to_memory(), dtype=np.uint8,
                         shape=[thumb.height, thumb.width, thumb.bands])
        canvas = cv2.cvtColor(mem[:,:,:3], cv2.COLOR_RGB2BGR) if thumb.bands>=3 \
                 else cv2.cvtColor(mem, cv2.COLOR_GRAY2BGR)

        # 蓝网格 (轮廓内有效1mm²)
        for r in valid_rects[:10000]:
            x1=int(r[0]*VIZ_SCALE); y1=int(r[1]*VIZ_SCALE)
            x2=int(r[2]*VIZ_SCALE); y2=int(r[3]*VIZ_SCALE)
            cv2.rectangle(canvas, (x1,y1), (x2,y2), (255,128,0), 1, cv2.LINE_AA)

        # 按阶段着色: 绿=存活 红=conf杀 (KNN杀不显示)
        for i in range(len(bboxes)):
            if stage[i] in (3, 5):
                continue
            x1=int(bboxes[i,0]*VIZ_SCALE); y1=int(bboxes[i,1]*VIZ_SCALE)
            x2=int(bboxes[i,2]*VIZ_SCALE); y2=int(bboxes[i,3]*VIZ_SCALE)
            color = COLOR_MAP.get(stage[i], (0,255,0))
            cv2.rectangle(canvas, (x1,y1), (x2,y2), color, 1, cv2.LINE_AA)
            if confs is not None and i < len(confs):
                cv2.putText(canvas, f'{confs[i]:.2f}', (x1, max(0, y1-2)),
                            cv2.FONT_HERSHEY_DUPLEX, 0.45, color, 1, cv2.LINE_AA)

        if raw_poly is not None and len(raw_poly)>0:
            cv2.polylines(canvas, [(raw_poly*VIZ_SCALE).astype(np.int32)], True, (128,128,128), 1, cv2.LINE_AA)
        if smooth_poly is not None and len(smooth_poly)>0:
            cv2.polylines(canvas, [(smooth_poly*VIZ_SCALE).astype(np.int32)], True, (0,0,255), 3, cv2.LINE_AA)

        n_green = (stage==0).sum(); n_red = (stage==3).sum()
        txt = f'MC:{valid_count} Area:{area_mm2:.1f}mm2 | Green:{n_green} Red:{n_red}'
        (tw,th),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.2, 2)
        cv2.rectangle(canvas, (canvas.shape[1]-tw-25,10), (canvas.shape[1]-5,th+25), (0,0,0), -1)
        cv2.putText(canvas, txt, (canvas.shape[1]-tw-15,th+15),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (0,255,255), 2, cv2.LINE_AA)
        return _write_jpeg(out_path, canvas, 95)
    except Exception as e:
        logging.error(f"渲染失败 {out_path}: {e}"); return False


def main(params, force=False):
    ensure_dirs()
    stage5_config, stage5_hash = build_stage5_config(params)
    ALPHA_MM = params["ALPHA_MM"]; SMOOTH_SIGMA = params["SMOOTH_SIGMA"]
    MICRON = params["MICRON"]; PX_MM = 1000 / MICRON; VIZ_SCALE = params["VIZ_SCALE"]
    logger = setup_run_log("boundary", ALPHA_MM=ALPHA_MM, MICRON=MICRON, SMOOTH_SIGMA=SMOOTH_SIGMA,
                           VIZ_SCALE=VIZ_SCALE, PX_MM=PX_MM, stage5_hash=stage5_hash)
    term("INFO", "==== fit_boundary ====")
    term("INFO", f"[配置] stage5_hash={stage5_hash[:16]} | ALPHA={ALPHA_MM}mm | "
                 f"MICRON={MICRON} | smooth={SMOOTH_SIGMA} | viz={VIZ_SCALE}")

    if not os.path.exists(FILTERED_DIR):
        logger.error(f"目录不存在: {FILTERED_DIR}")
        term("WARNING", f"目录不存在: {FILTERED_DIR}"); return

    filtered_files = [f for f in os.listdir(FILTERED_DIR)
                      if f.endswith('.parquet') and not f.startswith('A_')]
    logger.info(f"[扫描] {len(filtered_files)} 个过滤后parquet")
    term("INFO", f"[扫描] {len(filtered_files)} 个过滤后parquet")

    # 预扫描已有渲染图, 记录路径用于 mtime 校验
    render_files = {}
    render_root = os.path.join(BOUNDARY_DIR, "_viz")
    if os.path.isdir(render_root):
        for root, _, files in os.walk(render_root):
            for f in files:
                if f.endswith('_mc.jpg'):
                    render_files[f] = os.path.join(root, f)

    summary = []
    total = len(filtered_files)
    source_paths = []
    for i, ff in enumerate(pbar := tqdm(filtered_files, desc="Alpha Shape+MC")):
        # 从 filtered 文件名精确提取 md5
        md5 = extract_filtered_md5(ff)
        if not md5:
            pbar.write(f"  {ff}: 无法提取MD5, 跳过"); continue

        # 跳过条件: 边界JSON + 灰线JSON + 渲染图均存在, 且不比 grayline 旧, 且阶段5参数一致
        render_name = ff.replace('.parquet', '_mc.jpg')
        bj_path = os.path.join(BOUNDARY_DIR, ff.replace('.parquet', '_mc.json'))
        grayline_path = os.path.join(BOUNDARY_DIR, "_grayline", f"grayline_{md5}.json")
        if not force and os.path.exists(bj_path) and os.path.exists(grayline_path) and render_name in render_files:
            try:
                with open(bj_path, 'r', encoding='utf-8') as _bf:
                    _old_bj = json.load(_bf)
                _g_mtime = os.path.getmtime(grayline_path)
                _fresh = (os.path.getmtime(bj_path) >= _g_mtime and
                          os.path.getmtime(render_files[render_name]) >= _g_mtime)
                _hash_ok = _old_bj.get("stage5_config_hash") == stage5_hash
                if _fresh and _hash_ok:
                    pbar.write(f"  {ff}: 跳过 (已完成, hash/mtime 一致)")
                    continue
                pbar.write(f"  {ff}: 边界/渲染过期或参数变化, 重新生成")
            except Exception:
                pass  # JSON 损坏 → 重新生成

        # 直接读取过滤后 parquet
        fpath = os.path.join(FILTERED_DIR, ff)
        try:
            df_filt = pd.read_parquet(fpath)
        except Exception as e:
            pbar.write(f"  {ff}: 读取filtered parquet失败 ({e})"); continue
        if df_filt.empty or 'bbox_abs' not in df_filt.columns or 'confidence' not in df_filt.columns:
            pbar.write(f"  {ff}: 缺少必要列"); continue

        bboxes = np.stack(df_filt['bbox_abs'].values)
        confs = df_filt['confidence'].values
        cx = (bboxes[:,0]+bboxes[:,2])/2; cy = (bboxes[:,1]+bboxes[:,3])/2
        clean_pts = np.column_stack([cx, cy])
        stage = np.zeros(len(clean_pts), dtype=int)  # 全是存活点, stage=0

        # 加载灰线+红线+MC网格 (3_filter_noise.py 已算好)
        viz_raw_poly = None; viz_smooth_poly = None; used_alpha = ALPHA_MM
        grayline_params = {}
        valid_count = 0; valid_rects = []; area_mm2 = 0.0
        grayline_path = os.path.join(BOUNDARY_DIR, "_grayline", f"grayline_{md5}.json")
        if os.path.exists(grayline_path):
            try:
                with open(grayline_path, 'r', encoding='utf-8') as _gf:
                    gld = json.load(_gf)
                grayline_params = gld.get("params", {}) or {}
                used_alpha = grayline_params.get("alpha_mm", ALPHA_MM)
                grayline_px_mm = grayline_params.get("px_per_mm", PX_MM)
                if not grayline_params:
                    logger.warning(f"  [溯源] {ff}: grayline 缺少 params, 回退阶段5常量")
                viz_raw_poly = np.array(gld["grayline"])
                if "smoothline" in gld:
                    viz_smooth_poly = np.array(gld["smoothline"])
                    area_mm2 = 0.5*abs(np.dot(viz_smooth_poly[:,0],np.roll(viz_smooth_poly[:,1],-1))
                                     - np.dot(np.roll(viz_smooth_poly[:,0],-1),viz_smooth_poly[:,1])) / grayline_px_mm**2
                valid_count = gld.get("valid_count", 0)
                valid_rects = gld.get("valid_rects", [])
            except Exception: pass

        if viz_smooth_poly is None:
            pbar.write(f"  {ff}: 无smoothline, 跳过"); continue
        smooth_poly = viz_smooth_poly
        raw_poly = viz_raw_poly if viz_raw_poly is not None else smooth_poly

        source_name = ff  # fallback

        try:

            # 找任务JSON → 获取source_path (优先按 md5 精确查找)
            jp = None
            if md5:
                cands = find_task_jsons_by_md5(md5)
                if len(cands) == 1:
                    jp = cands[0]
                elif len(cands) > 1:
                    logger.warning(f"[溯源] {ff}: md5={md5} 对应多个 task JSON, 回退 tile_id 反查")
            if jp is None:
                jp = find_task_json_for_filtered(ff)
            source_path = None; best_page = 0; meta = {}
            if jp:
                meta = get_task_meta(jp)
                source_path = meta.get("source_path","")
                best_page = meta.get("best_page",0)

            source_name = os.path.basename(source_path) if source_path else ff
            logger.info("-" * 60)
            logger.info(f"[{i+1}/{total}] {source_name} | {len(clean_pts)} 点"
                        + (f" | alpha={used_alpha}mm" if used_alpha != ALPHA_MM else ""))

            if smooth_poly is None:
                logger.warning(f"[跳过] {source_name}: 无smooth边界")
                pbar.write(f"  {ff}: Alpha Shape失败"); continue
            if source_path:
                source_paths.append(source_path)

            logger.info(f"[AS] 面积={area_mm2:.1f}mm^2 | MC网格={valid_count}")

            # 边界JSON
            bj_path = os.path.join(BOUNDARY_DIR, boundary_json_name(source_path) if source_path
                                    else ff.replace('.parquet','_mc.json'))
            params_source = "grayline" if grayline_params else "stage5_fallback"
            bj = {
                "source": source_path,
                "params": {
                    "ALPHA_MM": used_alpha,
                    "MICRON": grayline_params.get("micron", MICRON),
                    "PX_MM": grayline_params.get("px_per_mm", PX_MM),
                    "SMOOTH_SIGMA": grayline_params.get("smooth_sigma", SMOOTH_SIGMA),
                    "SHRINK_FACTOR": grayline_params.get("shrink_factor"),
                    "filter_config_hash": grayline_params.get("filter_config_hash"),
                    "alpha_preset": ALPHA_MM,
                    "params_source": params_source,
                },
                "stage5_config_hash": stage5_hash,
                "stage5_params": stage5_config,
                "counts": {"clean_points":len(clean_pts),"valid_grids":valid_count},
                "boundary_area_mm2": round(area_mm2,2), "area_from_grids_mm2": round(valid_count,2),
                "boundary_smooth": smooth_poly.tolist(),
                "boundary_raw": raw_poly.tolist() if raw_poly is not None else None,
            }
            with open(bj_path, 'w', encoding='utf-8') as f:
                json.dump(bj, f, indent=2, ensure_ascii=False)

            # 渲染
            tiff_path = find_source_tiff(source_path) if source_path else None
            viz_path = None
            render_ok = False; render_reason = ""
            if tiff_path and source_path:
                raw_base = RAW_DIR.replace('\\', '/').rstrip('/')
                rel = source_path.replace('\\', '/')
                if rel.startswith(raw_base + '/'):
                    blade_name = rel[len(raw_base)+1:].split('/')[0]
                else:
                    blade_name = '_unknown'
                _viz_name = "_viz"
                viz_subdir = os.path.join(BOUNDARY_DIR, _viz_name, blade_name)
                os.makedirs(viz_subdir, exist_ok=True)
                viz_path = os.path.join(viz_subdir, mc_viz_name(source_path))
                if viz_raw_poly is not None:
                    raw_poly = viz_raw_poly  # 用灰线A, 不重画
                render_ok = render_mc(tiff_path, bboxes, confs, stage, raw_poly, smooth_poly, valid_rects,
                                      valid_count, area_mm2, viz_path, best_page, viz_scale=VIZ_SCALE)
                if not render_ok:
                    render_reason = "render_mc returned False"
                    logger.warning(f"[渲染] ✗ {render_reason}")
                else:
                    logger.info(f"[渲染] ✓ → {viz_path}")
            elif not tiff_path:
                render_reason = "source TIFF not found"
                logger.warning(f"[渲染] ✗ {render_reason}")
            elif not source_path:
                render_reason = "source_path unknown (no task JSON)"
                logger.warning(f"[渲染] ✗ {render_reason}")

            summary.append({
                "source": source_name, "clean_points": len(clean_pts),
                "alpha_used": used_alpha,
                "as_area_mm2": round(area_mm2,2), "mc_grids": valid_count,
                "mc_area_mm2": round(valid_count,2),
                "rendered": render_ok, "render_note": render_reason if not render_ok else "",
            })

            # 写 manifest
            mdata = {
                "status": "done",
                "output": bj_path,
                "rendered": render_ok,
                "area_mm2": round(area_mm2, 2),
            }
            if not render_ok:
                mdata["render_error"] = render_reason
            if source_path:
                update_manifest(source_path, "boundary", mdata)

            logger.info(f"[完成] {source_name} ✓  (alpha={used_alpha}mm)")
            pbar.write(f"  {source_name}: {len(clean_pts)}pts alpha={used_alpha}mm AS:{area_mm2:.1f}mm2 MC:{valid_count}grids" +
                 (f" [FAIL]无渲染({render_reason})" if not render_ok else f" [OK][{manifest_status(source_path)}]" if source_path else ""))

        except Exception as e:
            logger.error(f"[失败] {ff}: {e}", exc_info=True)
            pbar.write(f"  {ff}: 异常跳过 ({e})")
        finally:
            gc.collect()

    term("INFO", f"[汇总] {len(summary)} 张源图")
    logger.info("=" * 60)
    logger.info(f"[汇总] {len(summary)}/{total} 张源图")
    if summary:
        ok = sum(1 for s in summary if s.get("rendered"))
        fail = len(summary) - ok
        logger.info(f"[汇总] 渲染: {ok} 成功, {fail} 失败")
        term("INFO", f"[汇总] 渲染: {ok} 成功{f' {fail} 失败' if fail > 0 else ''}")
        pd.DataFrame(summary).to_csv(MC_SUMMARY_CSV, index=False, encoding='utf-8-sig')
        logger.info(f"[汇总] CSV → {MC_SUMMARY_CSV}")
        term("INFO", f"[汇总] {MC_SUMMARY_CSV}")

    # 对账
    if source_paths:
        logger.info("-" * 60)
        logger.info("[对账] 开始交叉验证...")
        audit_lines = verify_all_sources(list(set(source_paths)))
        for line in audit_lines:
            logger.info(f"  {line}")
        term("INFO", audit_lines[-1])

if __name__ == "__main__":
    try:
        main(dict(DEFAULT_BOUNDARY_PARAMS), force="--force" in sys.argv)
    except Exception as e:
        logging.error(f"管线异常: {e}", exc_info=True)
        sys.exit(1)
