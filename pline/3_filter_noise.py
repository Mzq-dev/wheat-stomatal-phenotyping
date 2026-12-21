# -*- coding: utf-8 -*-
"""
filter_noise.py — 纯过滤管线
==============================
读 pline_result/inference/*.parquet, 逐源图执行:
  退化椭圆 → NMS(面积加权+AR<=3.8&w/h>=1) → 形态过滤(AR>3.8|area<1656) → KNN空间过滤
输出 pline_result/filtered/*.parquet + A_Filter_Summary.csv
"""

import numpy as np, pandas as pd, torch, os, gc, logging, cv2, json, hashlib, sys
from torchvision.ops import nms as torch_nms
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from scipy.spatial import Delaunay, QhullError
from scipy.ndimage import uniform_filter1d
from scipy.interpolate import interp1d
from matplotlib.path import Path as MplPath2
try:
    from .pipeline_naming import (INFERENCE_DIR, FILTERED_DIR, FILTER_SUMMARY_CSV,
                                  find_task_json_from_parquet, get_task_meta,
                                  filtered_parquet_name, ensure_dirs, term,
                                  init_manifest, update_manifest, read_manifest, manifest_status,
                                  setup_run_log, verify_all_sources,
                                  MANIFEST_DIR)
except ImportError:
    from pipeline_naming import (INFERENCE_DIR, FILTERED_DIR, FILTER_SUMMARY_CSV,
                                  find_task_json_from_parquet, get_task_meta,
                                  filtered_parquet_name, ensure_dirs, term,
                                  init_manifest, update_manifest, read_manifest, manifest_status,
                                  setup_run_log, verify_all_sources,
                                  MANIFEST_DIR)

def build_filter_config(params):
    """从 PARAMS 生成完整配置快照和稳定 hash。"""
    keys = (
        "IOU", "AR_HI", "AREA_LO", "DEGEN_RATIO", "CONF_LO",
        "RESCUE_D_MULT", "RESCUE_BAND", "KNN_K", "KNN_MULT",
        "MICRON", "ALPHA_MM", "SMOOTH_SIGMA", "SHRINK_FACTOR", "HI_CONF",
    )
    cfg = {k: params[k] for k in keys}
    cfg_hash = hashlib.md5(
        json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return cfg, cfg_hash

def filter_degenerate_ellipses(df, params):
    """Stage 0: 椭圆退化检测 — 剔除 fitEllipse 半长轴 > 外框对角线×DEGEN_RATIO 的气孔"""
    DEGEN_RATIO = params["DEGEN_RATIO"]
    n = len(df)
    if n == 0 or 'polygon_abs' not in df.columns:
        return np.ones(n, dtype=bool), 0

    mask = np.ones(n, dtype=bool)
    degen_count = 0
    for i in range(n):
        poly = df.iloc[i]['polygon_abs']
        try:
            # 兼容两种 polygon 格式:
            #   [[x,y],...] 列表            → np.array 直接转
            #   [array([x,y]),...] object array → np.stack
            try:
                pts = np.array(poly, dtype=np.float32)
            except (ValueError, TypeError):
                pts = np.stack(poly).astype(np.float32)

            if pts.ndim == 1 and len(pts) >= 4 and len(pts) % 2 == 0:
                pts = pts.reshape(-1, 2)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 5:
                continue
            px1, py1 = pts.min(axis=0); px2, py2 = pts.max(axis=0)
            pbox_diag = np.sqrt((px2 - px1)**2 + (py2 - py1)**2)
            ellipse = cv2.fitEllipse(pts.reshape(-1, 1, 2))
            (cx, cy), (ma, MA), angle = ellipse
            semi_major = max(ma, MA)
            if semi_major > pbox_diag * DEGEN_RATIO:
                mask[i] = False
                degen_count += 1
        except Exception:
            pass  # fitEllipse失败/cv2异常 → 保守保留
    return mask, degen_count


def process_image(source_path, parquet_files, params, config, config_hash, failed_tiles=None):
    """对一张源图的全部parquet执行过滤管线"""
    IOU = params["IOU"]; AR_HI = params["AR_HI"]; AREA_LO = params["AREA_LO"]
    CONF_LO = params["CONF_LO"]; HI_CONF = params["HI_CONF"]; DEGEN_RATIO = params["DEGEN_RATIO"]
    RESCUE_D_MULT = params["RESCUE_D_MULT"]; RESCUE_BAND = params["RESCUE_BAND"]
    KNN_K = params["KNN_K"]; KNN_MULT = params["KNN_MULT"]
    MICRON = params["MICRON"]; PX_MM = 1000 / MICRON; ALPHA_MM = params["ALPHA_MM"]
    SMOOTH_SIGMA = params["SMOOTH_SIGMA"]; SHRINK_FACTOR = params["SHRINK_FACTOR"]
    coverage_complete = (failed_tiles == 0) if failed_tiles is not None else None
    dfs = []
    for f in parquet_files:
        try:
            df = pd.read_parquet(f)
            if not df.empty: dfs.append(df)
        except Exception as e: logging.error(f"读取失败 {os.path.basename(f)}: {e}")
    if not dfs: return None
    df_all = pd.concat(dfs, ignore_index=True)
    before_count = len(df_all)

    # Stage 0: 椭圆退化过滤
    degen_mask, degen_killed = filter_degenerate_ellipses(df_all, params)
    if degen_killed > 0:
        df_all = df_all.iloc[degen_mask].reset_index(drop=True)
    if len(df_all) == 0:
        logging.warning(f"[跳过] {os.path.basename(source_path)}: 退化过滤后无剩余点")
        return None

    bboxes_all = np.stack(df_all['bbox_abs'].values)
    areas_all = (bboxes_all[:,2]-bboxes_all[:,0])*(bboxes_all[:,3]-bboxes_all[:,1])

    # NMS (面积加权 + AR<=3.8 & w/h>=1 筛选)
    ws_all = bboxes_all[:,2]-bboxes_all[:,0]; hs_all = bboxes_all[:,3]-bboxes_all[:,1]
    ars_all = np.maximum(ws_all,hs_all)/(np.minimum(ws_all,hs_all)+1e-6)
    woh_all = ws_all/(hs_all+1e-6)
    bad = (ars_all > AR_HI) | (woh_all < 1.0)
    nms_scores = areas_all.copy().astype(np.float32); nms_scores[bad] = 0.0
    boxes_t = torch.tensor(bboxes_all, dtype=torch.float32)
    keep = torch_nms(boxes_t, torch.tensor(nms_scores, dtype=torch.float32), IOU).cpu().numpy()

    bboxes = bboxes_all[keep]; areas = areas_all[keep]
    ws = bboxes[:,2]-bboxes[:,0]; hs = bboxes[:,3]-bboxes[:,1]
    ars = np.maximum(ws,hs)/(np.minimum(ws,hs)+1e-6)
    cx = (bboxes[:,0]+bboxes[:,2])/2; cy = (bboxes[:,1]+bboxes[:,3])/2
    all_pts = np.column_stack([cx,cy])

    # 形态过滤
    morph = (ars > AR_HI) | (areas < AREA_LO)
    confs_nms = df_all.iloc[keep]['confidence'].values

    # ---- 置信度过滤 + 方向救援 ----
    # conf<0.30 但水平+垂直方向都有 hi-conf(>0.8)邻居 → 真实气孔, 救援保留
    low_conf = np.zeros(len(all_pts), dtype=bool)
    conf_killed = 0
    hi_mask = confs_nms > HI_CONF
    if hi_mask.sum() >= 2 and len(all_pts) > 10:
        hi_pts = all_pts[hi_mask]
        # 计算搜索半径 D = d10中位数 × RESCUE_D_MULT
        nn_d = NearestNeighbors(n_neighbors=min(11, len(all_pts))).fit(all_pts)
        d10_val = np.median(nn_d.kneighbors(all_pts)[0][:, -1])
        D = max(1, int(round(d10_val * RESCUE_D_MULT)))
        band = max(1.0, D * RESCUE_BAND)  # 方向条带宽度
        logging.info(f"[救援] d10中位数={d10_val:.1f}px, D={D}px, band={band:.1f}px")

        # 在半径 D 内找 hi-conf 邻居
        nn_hi = NearestNeighbors(radius=D).fit(hi_pts)
        nbrs = nn_hi.radius_neighbors(all_pts, return_distance=False)

        low_mask = confs_nms < CONF_LO
        low_conf = low_mask.copy()
        rescued = np.zeros(len(all_pts), dtype=bool)
        for i in np.where(low_mask)[0]:
            if len(nbrs[i]) < 2:
                continue
            nb = hi_pts[nbrs[i]]
            dx = np.abs(nb[:, 0] - all_pts[i, 0])
            dy = np.abs(nb[:, 1] - all_pts[i, 1])
            # 水平邻居: |dy| < band 且 |dx| ≤ D
            horiz = (dx <= D) & (dy < band)
            # 垂直邻居: |dx| < band 且 |dy| ≤ D
            vert  = (dy <= D) & (dx < band)
            # 两个方向都有邻居, 且不是同一个点
            if horiz.any() and vert.any():
                h_idx = np.where(horiz)[0]
                v_idx = np.where(vert)[0]
                if h_idx[0] != v_idx[0] or len(h_idx) > 1 or len(v_idx) > 1:
                    rescued[i] = True
        low_conf = low_mask & (~rescued)
    else:
        low_conf = confs_nms < CONF_LO
    conf_killed = int(low_conf.sum())

    # ---- KNN空间过滤 (最后一道, 仅在前面阶段存活点上自参照) ----
    knn = np.zeros(len(all_pts), dtype=bool)
    alive_before_knn = ~(morph | low_conf)
    alive_pts = all_pts[alive_before_knn]
    if len(alive_pts) > KNN_K:
        nn_knn = NearestNeighbors(n_neighbors=min(KNN_K + 1, len(alive_pts))).fit(alive_pts)
        dk, _ = nn_knn.kneighbors(alive_pts)
        dk = dk[:, -1]
        # 用存活点内部的 d10 中位数做标尺, 阈值 = 中位数 × KNN_MULT
        knn_mask = np.zeros(len(alive_pts), dtype=bool)
        knn_mask[dk > np.median(dk) * KNN_MULT] = True
        # 映射回 all_pts 索引
        knn[alive_before_knn] = knn_mask

    # ---- 后KNN灰线救援: 灰线内的conf杀点 → 救回 ----
    line_rescued = 0
    grayline_ok = False
    grayline_note = ""
    if len(all_pts) >= 3:
        try:
            knn_survived = all_pts[~(morph | low_conf | knn)]
            if len(knn_survived) >= 3:
                alpha_px = ALPHA_MM * PX_MM
                tri = Delaunay(knn_survived)
                s = tri.simplices; tp = tri.points
                a = tp[s[:,0]]; b = tp[s[:,1]]; c = tp[s[:,2]]
                cross = np.abs((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
                at_ = cross/2.0
                with np.errstate(divide='ignore'):
                    cr = np.where(at_>1e-12, np.linalg.norm(b-a,axis=1)*np.linalg.norm(c-b,axis=1)*np.linalg.norm(a-c,axis=1)/(4*at_), np.inf)
                kt = cr < alpha_px
                if kt.sum() < 3:
                    grayline_note = f"有效三角形={kt.sum()} < 3"
                    logging.info(f"[灰线] {os.path.basename(source_path)}: 跳过，{grayline_note}")
                if kt.sum() >= 3:
                    ec = {}
                    for si in s[kt]:
                        for e in [(si[0],si[1]),(si[1],si[2]),(si[2],si[0])]:
                            k = tuple(sorted(e)); ec[k] = ec.get(k,0)+1
                    be = [k for k,v in ec.items() if v==1]
                    if len(be) < 3:
                        grayline_note = f"边界边={len(be)} < 3"
                        logging.info(f"[灰线] {os.path.basename(source_path)}: 跳过，{grayline_note}")
                    if len(be) >= 3:
                        adj = {}
                        for ea,eb in be: adj.setdefault(ea,[]).append(eb); adj.setdefault(eb,[]).append(ea)
                        ring=[be[0][0],be[0][1]]; visited={tuple(sorted(be[0]))}
                        for _ in range(len(be)):
                            last=ring[-1]; found=False
                            for nb in adj.get(last,[]):
                                ek=tuple(sorted((last,nb)))
                                if ek not in visited: visited.add(ek); ring.append(nb); found=True; break
                            if not found: break
                        line_poly = tp[np.array(ring)]
                        # 平滑得到红线
                        raw_poly = line_poly
                        smooth_poly = None
                        if len(raw_poly) >= SMOOTH_SIGMA * 6:
                            nv = len(raw_poly); sigma = SMOOTH_SIGMA; pad = sigma*3
                            padded = np.vstack([raw_poly[-pad:],raw_poly,raw_poly[:pad]])
                            w = sigma*2+1
                            sx = uniform_filter1d(padded[:,0],w,mode='wrap')
                            sy = uniform_filter1d(padded[:,1],w,mode='wrap')
                            smoothed = np.column_stack([sx[pad:-pad],sy[pad:-pad]])
                            t_orig = np.linspace(0,1,nv+1)
                            xr = np.append(smoothed[:,0],smoothed[0,0]); yr = np.append(smoothed[:,1],smoothed[0,1])
                            t_new = np.linspace(0,1,201)[:-1]
                            smooth_poly_pts = np.column_stack([interp1d(t_orig,xr,kind='linear')(t_new),
                                                              interp1d(t_orig,yr,kind='linear')(t_new)])
                            # 内缩5%
                            cx_c, cy_c = smooth_poly_pts[:,0].mean(), smooth_poly_pts[:,1].mean()
                            smooth_poly = np.column_stack([
                                cx_c + (smooth_poly_pts[:,0] - cx_c) * SHRINK_FACTOR,
                                cy_c + (smooth_poly_pts[:,1] - cy_c) * SHRINK_FACTOR,
                            ])
                        # MC网格 (从smooth_poly + knn_survived点算)
                        valid_count = 0; valid_rects = []
                        if smooth_poly is not None and len(knn_survived) > 0:
                            half = PX_MM/2; padding = PX_MM
                            x_grid = np.arange(knn_survived[:,0].min()-padding, knn_survived[:,0].max()+padding, PX_MM)
                            y_grid = np.arange(knn_survived[:,1].min()-padding, knn_survived[:,1].max()+padding, PX_MM)
                            gx, gy = np.meshgrid(x_grid+half, y_grid+half)
                            bpath = MplPath2(smooth_poly)
                            dx_arr = np.array([-half, half, half, -half])
                            dy_arr = np.array([-half, -half, half, half])
                            centers = np.column_stack([gx.ravel(), gy.ravel()])
                            for cxv, cyv in centers:
                                corners = np.column_stack([cxv + dx_arr, cyv + dy_arr])
                                if bpath.contains_points(corners).all():
                                    valid_rects.append([float(cxv-half), float(cyv-half), float(cxv+half), float(cyv+half)])
                            valid_count = len(valid_rects)

                        path = MplPath2(line_poly)
                        inside = path.contains_points(all_pts)
                        # 灰线内的conf杀点 → 救回
                        line_rescued = int((low_conf & inside).sum())
                        low_conf[inside] = False
                        # 保存灰线+红线坐标
                        try:
                            import json as _json
                            grayline_dir = os.path.join(os.path.dirname(FILTERED_DIR), "boundary", "_grayline")
                            os.makedirs(grayline_dir, exist_ok=True)
                            md5_tag = os.path.splitext(filtered_parquet_name(source_path))[0].split('_')[1]
                            grayline_path = os.path.join(grayline_dir, f"grayline_{md5_tag}.json")
                            data = {"grayline": line_poly.tolist(), "valid_count": valid_count, "valid_rects": valid_rects}
                            data["params"] = {
                                "alpha_mm": ALPHA_MM,
                                "micron": MICRON,
                                "px_per_mm": PX_MM,
                                "smooth_sigma": SMOOTH_SIGMA,
                                "shrink_factor": SHRINK_FACTOR,
                                "filter_config_hash": config_hash,
                            }
                            if smooth_poly is not None:
                                data["smoothline"] = smooth_poly.tolist()
                            with open(grayline_path, 'w', encoding='utf-8') as _gf:
                                _json.dump(data, _gf)
                            if smooth_poly is None:
                                grayline_note = f"raw_poly={len(raw_poly)} 点，无法平滑"
                            else:
                                grayline_ok = True
                        except Exception as e:
                            grayline_note = f"grayline JSON 写入失败: {e}"
                            logging.warning(f"[灰线] {os.path.basename(source_path)}: {grayline_note}", exc_info=True)
            else:
                grayline_note = f"knn_survived={len(knn_survived)} < 3"
                logging.info(f"[灰线] {os.path.basename(source_path)}: 跳过，{grayline_note}")
        except Exception as e:
            grayline_note = f"{type(e).__name__}: {e}"
            logging.warning(f"[灰线] {os.path.basename(source_path)}: 边界/救援计算失败: {e}", exc_info=True)
    else:
        grayline_note = f"all_pts={len(all_pts)} < 3"
        logging.info(f"[灰线] {os.path.basename(source_path)}: 跳过，{grayline_note}")

    noise = morph | low_conf | knn
    survived = ~noise

    # 映射回原始df → 保存
    kept_in_nms = np.where(survived)[0]
    kept_orig_indices = keep[kept_in_nms]
    df_out = df_all.iloc[kept_orig_indices].reset_index(drop=True)

    out_name = filtered_parquet_name(source_path)
    out_path = os.path.join(FILTERED_DIR, out_name)
    df_out.to_parquet(out_path, compression='snappy')

    # 写 manifest
    update_manifest(source_path, "filter", {
        "status": "done",
        "output": out_path,
        "before": before_count,
        "after": int(survived.sum()),
        "failed_tiles": failed_tiles,
        "coverage_complete": coverage_complete,
        "grayline_ok": grayline_ok,
        "grayline_note": grayline_note,
        "config_hash": config_hash,
        "config": config,
        "skipped": False,
    })

    return {
        "img_name": os.path.basename(source_path),
        "md5": os.path.splitext(out_name)[0].split('_')[1],
        "before": before_count,
        "degen_killed": degen_killed,
        "conf_killed": conf_killed,
        "nms_removed": before_count - degen_killed - len(keep),
        "morph_killed": int(morph.sum()),
        "knn_killed": int(knn.sum()),
        "line_rescued": line_rescued,
        "after": int(survived.sum()),
        "failed_tiles": failed_tiles,
        "coverage_complete": coverage_complete,
        "grayline_ok": grayline_ok,
        "grayline_note": grayline_note,
        "config_hash": config_hash,
    }

def main(params, force_filter=False):
    ensure_dirs()
    config, config_hash = build_filter_config(params)
    IOU = params["IOU"]; AR_HI = params["AR_HI"]; AREA_LO = params["AREA_LO"]
    CONF_LO = params["CONF_LO"]; DEGEN_RATIO = params["DEGEN_RATIO"]
    RESCUE_D_MULT = params["RESCUE_D_MULT"]; RESCUE_BAND = params["RESCUE_BAND"]
    KNN_K = params["KNN_K"]; KNN_MULT = params["KNN_MULT"]
    MICRON = params["MICRON"]; ALPHA_MM = params["ALPHA_MM"]
    SMOOTH_SIGMA = params["SMOOTH_SIGMA"]; SHRINK_FACTOR = params["SHRINK_FACTOR"]
    logger = setup_run_log("filter", FILTER_CONFIG_HASH=config_hash, **config)
    term("INFO", "==== filter_noise ====")
    term("INFO", f"[配置] hash={config_hash[:16]} | MICRON={MICRON} | ALPHA={ALPHA_MM}mm | "
                 f"CONF_LO={CONF_LO} | KNN={KNN_K}x{KNN_MULT} | smooth={SMOOTH_SIGMA} shrink={SHRINK_FACTOR}")

    # 1. 扫描 → 溯源分组
    parquet_files = []
    for root, _, files in os.walk(INFERENCE_DIR):
        for f in files:
            if f.endswith('.parquet'): parquet_files.append(os.path.join(root, f))
    logger.info(f"[扫描] {len(parquet_files)} 个 parquet")
    term("INFO", f"[扫描] {len(parquet_files)} 个 parquet")

    source_map = {}
    source_failed = {}   # {source_path: failed_tiles}
    unmatched = []
    for pp in tqdm(parquet_files, desc="溯源分组"):
        bn = os.path.splitext(os.path.basename(pp))[0]
        jp = find_task_json_from_parquet(bn)
        if jp is None: unmatched.append(pp); continue
        try:
            meta = get_task_meta(jp)
            sp = meta.get("source_path","")
        except Exception: unmatched.append(pp); continue
        if not sp: unmatched.append(pp); continue
        if sp not in source_map: source_map[sp] = []
        source_map[sp].append(pp)
        try:
            with open(jp, 'r', encoding='utf-8') as jf:
                task_data = json.load(jf)
            ft = int(task_data.get("failed_tiles", 0) or 0)
            prev = source_failed.get(sp)
            source_failed[sp] = ft if prev is None else max(prev, ft)
        except Exception as e:
            logger.warning(f"[覆盖] 读取 failed_tiles 失败 {os.path.basename(jp)}: {e}")
            source_failed.setdefault(sp, None)

    logger.info(f"[分组] {len(source_map)} 源图, {len(unmatched)} 未溯源")
    for sp in source_map:
        logger.info(f"  {os.path.basename(sp)}: {len(source_map[sp])} parquet块")
    term("INFO", f"[分组] {len(source_map)} 源图 | {len(unmatched)} 未溯源")
    term("INFO", f"[配置] hash={config_hash[:16]} | 退化椭圆 x{DEGEN_RATIO} | NMS IoU={IOU} AR<={AR_HI} w/h>=1 | 形态 AR>{AR_HI}|area<{AREA_LO} | 置信度<{CONF_LO}(方向救援 D×{RESCUE_D_MULT}) | KNN(k={KNN_K} x{KNN_MULT}) | 灰线救援(alpha={ALPHA_MM}mm)")
    logger.info(f"[配置] DEGEN_RATIO={DEGEN_RATIO} CONF_LO={CONF_LO}")

    # 保存未溯源列表
    if unmatched:
        unmatched_path = os.path.join(FILTERED_DIR, "A_Unmatched_Parquets.txt")
        with open(unmatched_path, 'w', encoding='utf-8') as of:
            of.write(f"未溯源 parquet ({len(unmatched)} 个) — 找不到对应 task JSON:\n")
            for op in unmatched: of.write(f"  {op}\n")
        logger.warning(f"[未溯源] {len(unmatched)} 个 parquet 找不到 task JSON → {unmatched_path}")
        for op in unmatched: logger.warning(f"  未溯源: {op}")
        term("WARNING", f"[未溯源] {len(unmatched)} 个 parquet 找不到 task JSON → 已记录: {unmatched_path}")

    # 为每个匹配到的源图初始化 manifest
    for sp in source_map:
        init_manifest(sp)

    # 2. 逐图处理
    summary = []
    skipped_count = 0
    total = len(source_map)
    pbar = tqdm(source_map.items(), desc="过滤中", total=total)
    for i, (sp, files) in enumerate(pbar):
        img_name = os.path.basename(sp)
        out_name = filtered_parquet_name(sp)
        out_path = os.path.join(FILTERED_DIR, out_name)
        if os.path.exists(out_path) and not force_filter:
            try:
                df_check = pd.read_parquet(out_path)
                prev_m = read_manifest(sp)
                prev_step = ((prev_m or {}).get("steps", {}) or {}).get("filter", {}) or {}
                prev_hash = prev_step.get("config_hash")
                if prev_hash == config_hash:
                    logger.info(f"[跳过] {img_name}: 过滤结果已存在，配置 hash 一致 ({len(df_check)} 气孔)")
                    pbar.write(f"  {img_name}: 跳过 (已有 {len(df_check)} 点, hash 一致)")
                    update_manifest(sp, "filter", {
                        "status": "done",
                        "output": out_path,
                        "before": prev_step.get("before"),
                        "after": len(df_check),
                        "skipped": True,
                        "config_hash": config_hash,
                    })
                    skipped_count += 1
                    continue
                logger.warning(f"[重算] {img_name}: 过滤配置变化或缺失 (记录={prev_hash or '无'}, 当前={config_hash})")
                term("WARNING", f"[重算] {img_name}: 过滤配置变化或缺失")
            except Exception:
                pass  # 文件损坏, 重新过滤
        elif force_filter and os.path.exists(out_path):
            logger.warning(f"[强制] {img_name}: --force-filter，忽略已有结果")
            term("WARNING", f"[强制] {img_name}: 重新过滤")

        logger.info("-" * 60)
        logger.info(f"[{i+1}/{total}] {img_name} | {len(files)} parquet块")

        try:
            r = process_image(sp, files, params, config, config_hash,
                              failed_tiles=source_failed.get(sp))
        except Exception as e:
            logger.error(f"[失败] {img_name}: {e}", exc_info=True)
            pbar.write(f"  {img_name}: 异常跳过 ({e})")
            continue

        if r is None:
            logger.warning(f"[跳过] {img_name}: 无有效数据")
            continue

        summary.append(r)
        ft = r.get("failed_tiles")
        if ft:
            logger.warning(f"  [覆盖] failed_tiles={ft}，该图覆盖不完整")
            pbar.write(f"  {img_name}: ⚠ failed_tiles={ft} 覆盖不完整")
        if not r.get("grayline_ok"):
            note = r.get("grayline_note") or "未知原因"
            logger.warning(f"  [灰线] {img_name}: 边界未生成 ({note})")
            pbar.write(f"  {img_name}: ⚠ 边界未生成 ({note})")
        b = r['before']; d = r['degen_killed']; cf = r['conf_killed']; n = r['nms_removed']; m = r['morph_killed']; kn = r['knn_killed']; lr = r.get('line_rescued',0); a = r['after']
        logger.info(f"[完成] {img_name}:")
        logger.info(f"  原始检出: {b}")
        logger.info(f"  Stage 0 退化椭圆: {d} 剔除 ({100*d/b:.2f}%)" if d > 0 else f"  Stage 0 退化椭圆: 0 剔除")
        logger.info(f"  Stage 1 面积加权NMS: {n} 剔除 ({100*n/b:.2f}%)")
        logger.info(f"  Stage 2 形态过滤:   {m} 剔除 ({100*m/b:.2f}%)")
        logger.info(f"  Stage 3 置信度<{CONF_LO}: {cf} 剔除 ({100*cf/b:.2f}%)" if cf > 0 else f"  Stage 3 置信度<{CONF_LO}: 0 剔除")
        logger.info(f"  Stage 4 KNN空间:    {kn} 剔除 ({100*kn/b:.2f}%)")
        logger.info(f"  灰线救援:          {lr} 救回")
        logger.info(f"  最终保留: {a}  ({100*a/b:.2f}%)")
        pbar.write(f"  {img_name}: {b}→退化:{d} NMS:{n} 形态:{m} conf:{cf} KNN:{kn} 救回:{lr} →{a}  [{manifest_status(sp)}]")
        gc.collect()

    # 3. 汇总
    total_before = sum(s['before'] for s in summary)
    total_after  = sum(s['after'] for s in summary)
    total_degen  = sum(s['degen_killed'] for s in summary)
    total_nms    = sum(s['nms_removed'] for s in summary)
    total_morph  = sum(s['morph_killed'] for s in summary)
    total_conf   = sum(s['conf_killed'] for s in summary)
    total_line   = sum(s.get('line_rescued',0) for s in summary)
    total_knn    = sum(s['knn_killed'] for s in summary)
    pct_degen = f"{100*total_degen/total_before:.1f}%" if total_before else "-"
    pct_nms   = f"{100*total_nms/total_before:.1f}%" if total_before else "-"
    pct_morph = f"{100*total_morph/total_before:.1f}%" if total_before else "-"
    pct_conf  = f"{100*total_conf/total_before:.1f}%" if total_before else "-"
    pct_knn   = f"{100*total_knn/total_before:.1f}%" if total_before else "-"
    pct_keep  = f"{100*total_after/total_before:.1f}%" if total_before else "-"

    logger.info("=" * 60)
    logger.info(f"[汇总] {len(summary)}/{len(source_map)} 源图:")
    logger.info(f"  原始检出总计:   {total_before}")
    logger.info(f"  Stage 0 退化椭圆: {total_degen} 剔除 ({pct_degen})" if total_degen > 0 else f"  Stage 0 退化椭圆: 0 剔除")
    logger.info(f"  Stage 1 面积加权NMS: {total_nms} 剔除 ({pct_nms})")
    logger.info(f"  Stage 2 形态过滤:   {total_morph} 剔除 ({pct_morph})")
    logger.info(f"  Stage 3 置信度<{CONF_LO}: {total_conf} 剔除 ({pct_conf})" if total_conf > 0 else f"  Stage 3 置信度<{CONF_LO}: 0 剔除")
    logger.info(f"  Stage 4 KNN空间:    {total_knn} 剔除 ({pct_knn})")
    logger.info(f"  灰线救援:          {total_line} 救回")
    logger.info(f"  最终保留总计:   {total_after}  (保留率: {pct_keep})")
    term("INFO", f"[过滤汇总] 处理:{len(summary)} 跳过:{skipped_count} | {total_before}→退化:{total_degen}({pct_degen}) NMS:{total_nms}({pct_nms}) 形态:{total_morph}({pct_morph}) conf:{total_conf}({pct_conf}) KNN:{total_knn}({pct_knn}) 救回:{total_line} →{total_after}({pct_keep})")
    if skipped_count:
        logger.info(f"[跳过] {skipped_count} 张图已存在且配置 hash 一致")
        term("INFO", f"[跳过] {skipped_count} 张图已存在且配置 hash 一致")
    incomplete = [s for s in summary if s.get("failed_tiles")]
    if incomplete:
        logger.warning(f"[覆盖] {len(incomplete)} 张图有切片失败（failed_tiles>0），覆盖不完整 — 详见 A_Filter_Summary.csv")
        term("WARNING", f"[覆盖] {len(incomplete)} 张图有切片失败（failed_tiles>0），详见 A_Filter_Summary.csv")
    else:
        logger.info("[覆盖] 所有已过滤源图 failed_tiles=0")
    grayline_fail = [s for s in summary if s.get("grayline_ok") is False]
    if grayline_fail:
        logger.warning(f"[灰线] {len(grayline_fail)} 张图边界未生成")
        term("WARNING", f"[灰线] {len(grayline_fail)} 张图边界未生成，详见日志")
    if unmatched:
        logger.warning(f"[汇总] {len(unmatched)} 个未溯源 parquet 被跳过")
        term("WARNING", f"[汇总] ⚠ {len(unmatched)} 个未溯源 parquet 被跳过 — 详见 A_Unmatched_Parquets.txt")
    if summary:
        pd.DataFrame(summary).to_csv(FILTER_SUMMARY_CSV, index=False, encoding='utf-8-sig')
        logger.info(f"[汇总] CSV → {FILTER_SUMMARY_CSV}")
        term("INFO", f"[汇总] {FILTER_SUMMARY_CSV}")

    # 4. 对账
    if source_map:
        logger.info("-" * 60)
        logger.info("[对账] 开始交叉验证...")
        audit_lines = verify_all_sources(list(source_map.keys()))
        for line in audit_lines:
            logger.info(f"  {line}")
        term("INFO", audit_lines[-1])  # 终端只打印结论行

if __name__ == "__main__":
    PARAMS = {
        # NMS IoU 阈值。0 = 任何重叠都按面积分数压制低分框；调大保留更多重叠框（可能增加重复点）
        "IOU": 0.0,
        # 长宽比上限 AR=max(w,h)/min(w,h)。调小更严（多杀细长框），调大更宽松（保留细长/粘连目标）
        "AR_HI": 3.80,
        # bbox 面积下限 (px²)。调大更严（多杀小目标/噪声），调小更宽松；换分辨率需按 (0.48/MICRON)² 缩放
        "AREA_LO": 1656,
        # Stage 3 置信度下限。低于它先判噪声；调大更严，调小保留更多低分点（假阳性↑）
        "CONF_LO": 0.30,
        # 方向救援的 hi-conf 锚点阈值。调大要求邻居更可信（救援更少），调小救援更多
        "HI_CONF": 0.80,
        # 退化椭圆阈值：半长轴 > bbox 对角线 × 此值则剔除。调小更严，调大更宽松
        "DEGEN_RATIO": 2.0,
        # 方向救援半径 = d10 中位数 × 此值（内部至少 1px）。调大救回更多低分点（召回↑，假阳性↑）
        "RESCUE_D_MULT": 0.25,
        # 方向救援条带宽度 = D × 此值。调大方向判定更宽松，救回更多
        "RESCUE_BAND": 0.25,
        # KNN 近邻数。需与气孔排列密度匹配；k 越大越看远端邻域，孤立点判定更平滑
        "KNN_K": 10,
        # KNN 阈值 = 存活点 d_k 中位数 × 此值。调大更宽松（保留更多孤立点），调小更严格
        "KNN_MULT": 2.0,
        # 物理像素尺寸 (µm/px)。影响 alpha 半径、1mm² 网格、面积；必须与成像标定一致
        "MICRON": 0.48,
        # Alpha Shape 半径 (mm)。调大边界更饱满/更易桥接空洞（灰线救援更多），调小边界更紧/更易碎片化
        "ALPHA_MM": 1.0,
        # 边界平滑窗口（窗口=2σ+1）。调大更平滑但可能削角；调小更贴合原始边界但更抖
        "SMOOTH_SIGMA": 5,
        # 向质心内缩比例。0.95 = 线性缩 5%（面积约 -10%）；调小缩得更多，调大更接近原始边界
        "SHRINK_FACTOR": 0.95,
    }
    try:
        main(PARAMS, force_filter="--force-filter" in sys.argv)
    except Exception as e:
        logging.error(f"管线异常: {e}", exc_info=True)
