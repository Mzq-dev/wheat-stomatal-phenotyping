# -*- coding: utf-8 -*-
"""
================================================================
【VSI/TIFF 智能任务规划员 - 家族路径归档版】
================================================================
更新逻辑：
1. 路径溯源归档：通过正则匹配路径中的 `Blade_No.\d+` 层级。
   - 例如：路径中包含 "Blade_No.03_My-Blade"，则会在 1_Tasks_Queue 下创建该文件夹。
2. 彻底弃用 n=-1 参数，避免 libvips 触发页属性强一致性校验。
3. 逐页尝试独立加载 (page=i)，遇到格式不匹配的页面自动跳过。
4. 自动计算各页面积 (Width * Height)，确保锁定分辨率最高的一层。
5. 命名：归档目录直接使用原始文件夹名；文件名保留原 stem，仅替换特殊字符，不做中英翻译。
================================================================
"""

import os
import json
import re
import pyvips
import logging
try:
    from .pipeline_naming import register_source_content, source_shortname
except ImportError:
    from pipeline_naming import register_source_content, source_shortname
import hashlib
import gc
from datetime import datetime

class VSITaskPlanner:
    def __init__(self, tile_size=800, overlap_ratio=0.2, research_root=""):
        self.tile_size = tile_size
        self.overlap_ratio = overlap_ratio
        self.stride = int(tile_size * (1 - overlap_ratio))
        self.research_root = research_root

        try:
            from .pipeline_naming import LOG_DIR as _LOG_DIR
        except ImportError:
            from pipeline_naming import LOG_DIR as _LOG_DIR
        self.log_base_dir = os.path.join(_LOG_DIR, "plan")
        self.integrity_log_dir = os.path.join(_LOG_DIR, "integrity")
        os.makedirs(self.log_base_dir, exist_ok=True)
        os.makedirs(self.integrity_log_dir, exist_ok=True)

    def _setup_leaf_logger(self, leaf_group_name):
        logger = logging.getLogger(leaf_group_name)
        if logger.hasHandlers():
            logger.handlers.clear()
        logger.setLevel(logging.INFO)
        log_path = os.path.join(self.log_base_dir, f"{leaf_group_name}.log")
        fh = logging.FileHandler(log_path, encoding='utf-8')
        sh = logging.StreamHandler()
        sh.setLevel(logging.WARNING)  # 终端只显示 WARNING 及以上，INFO 仅写入文件
        formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
        fh.setFormatter(formatter)
        sh.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(sh)
        return logger

    def _term(self, level, msg):
        """向终端输出一行（带时间戳和级别）。
           用于需要在终端可见的汇总/对账信息。文件日志已由 logger 独立写入。"""
        import sys
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f"{ts},000 [{level}] {msg}\n"
        sys.stdout.buffer.write(line.encode('utf-8'))
        sys.stdout.flush()

    def _find_leaf_root_folder(self, full_path):
        """
        核心逻辑：在路径中向上寻找包含 'Blade_No.' 加数字的文件夹名。
        未匹配时兜底为 RAW_DIR 下的第一级子文件夹（即叶片文件夹名）。
        """
        parts = full_path.replace('\\', '/').split('/')
        pattern = re.compile(r'Blade_No\.\d+', re.IGNORECASE)

        for part in reversed(parts):
            if pattern.search(part):
                return part

        # Fallback: 取 RAW_DIR 下的第一级子文件夹名 (叶片文件夹)
        raw_base = self._raw_dir.replace('\\', '/').rstrip('/').split('/')[-1]
        for i, part in enumerate(parts):
            if part == raw_base and i + 1 < len(parts):
                return parts[i + 1]

        # 最终兜底: 用 TIFF 文件名(无后缀), 保证全局唯一
        return os.path.splitext(os.path.basename(full_path))[0]

    def _get_robust_fingerprint(self, filepath):
        try:
            stats = os.stat(filepath)
            with open(filepath, 'rb') as f:
                header_hash = hashlib.md5(f.read(512 * 1024)).hexdigest()
            return {"size": stats.st_size, "mtime": stats.st_mtime, "header_hash": header_hash}
        except Exception: return None

    def _get_coordinates(self, length):
        coords = []; current = 0
        while True:
            if current + self.tile_size >= length:
                coords.append(max(0, length - self.tile_size))
                break
            coords.append(current)
            current += self.stride
        return sorted(list(set(coords)))

    def _load_planner_state(self, tasks_root_dir):
        """读取上次规划状态，用于区分"新增"与"再生"（JSON曾存在但被删除后重新生成）"""
        state_path = os.path.join(tasks_root_dir, ".planner_state.json")
        if not os.path.exists(state_path):
            return {}
        try:
            with open(state_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get("entries", {})
        except Exception:
            return {}

    def _save_planner_state(self, tasks_root_dir, entries, logger=None):
        """原子写入规划状态文件，失败不阻断主流程"""
        state_path = os.path.join(tasks_root_dir, ".planner_state.json")
        state = {
            "last_plan_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "entries": entries
        }
        try:
            tmp = state_path + ".tmp"
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            os.replace(tmp, state_path)
        except Exception as e:
            if logger:
                logger.warning(f"[状态保存] 规划状态文件写入失败: {e}")

    def _validate_task_json(self, json_path):
        """对已存在的任务JSON做结构完整性校验，返回问题列表（空列表=无问题）"""
        issues = []
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            return ["JSON无法读取"]
        metadata = data.get("metadata", {})
        tasks = data.get("tasks", [])
        claimed = metadata.get("total_tiles", 0)
        actual = len(tasks)
        if claimed != actual:
            issues.append(f"tiles数量不一致: metadata声称{claimed}个, tasks实际{actual}个")
        if not tasks:
            issues.append("tasks列表为空")
            return issues
        for i, task in enumerate(tasks):
            if "task_id" not in task:
                issues.append(f"task[{i}]缺少task_id字段")
            if "offset" not in task:
                issues.append(f"task[{i}]缺少offset字段")
        return issues

    def plan(self, input_dir, tasks_root_dir):
        self._raw_dir = input_dir  # 供 _find_leaf_root_folder 兜底逻辑使用
        batch_name = os.path.basename(input_dir.rstrip(os.sep))
        logger = self._setup_leaf_logger(batch_name)
        logger.info(f"==== 启动规划: {batch_name} ====")
        self._term("INFO", f"==== 启动规划: {batch_name} ====")
        logger.info(f"[配置] tile_size={self.tile_size}, overlap={self.overlap_ratio}, stride={self.stride}")
        self._term("INFO", f"[配置] tile_size={self.tile_size}, overlap={self.overlap_ratio}, stride={self.stride}")
        logger.info(f"[配置] 输入目录: {input_dir}")
        self._term("INFO", f"[配置] 输入目录: {input_dir}")
        logger.info(f"[配置] 输出目录: {tasks_root_dir}")
        self._term("INFO", f"[配置] 输出目录: {tasks_root_dir}")

        img_files = []
        for root, _, files in os.walk(input_dir):
            for f in files:
                if f.lower().endswith(('.vsi', '.tif', '.tiff')):
                    img_files.append(os.path.join(root, f))

        logger.info(f"[扫描] 发现 {len(img_files)} 个图像文件")
        self._term("INFO", f"[扫描] 发现 {len(img_files)} 个图像文件")
        # 规划状态追踪：区分新增 / 再生(JSON曾被删) / 更新(指纹变化) / 跳过
        prev_state = self._load_planner_state(tasks_root_dir)
        if prev_state:
            logger.info(f"[状态] 加载上次规划记录: {len(prev_state)} 个源图")
            self._term("INFO", f"[状态] 加载上次规划记录: {len(prev_state)} 个源图")
        new_count = 0
        replanned_count = 0
        updated_count = 0
        skip_count = 0
        error_count = 0
        content_new_count = 0    # 内容首次注册
        content_dup_count = 0    # 内容重复(同一图片多个路径)
        content_conflicts = []   # [(cur_path, conflict_paths, content_md5), ...] 真重复详情
        shortname_map = {}       # {shortname: [(path, content_md5), ...]} 检测同名不同内容
        current_entries = {}        # {abs_path: {json_path, fingerprint, total_tiles, plan_time}} 本次运行后保存
        skip_issues = {}            # {json_path: [issue1, issue2]} 跳过JSON的校验问题
        # 退路收集器：不在循环中逐条打 warning，末尾统一报告
        fallback_dirs = {}          # {目录名: 文件数} 路径缺少 Blade_No.XX
        fingerprint_failures = []   # [文件路径] 指纹读取失败

        for img_path in img_files:
            # 1. 路径溯源识别 (寻找 Blade_No.XX 文件夹)
            raw_leaf_root = self._find_leaf_root_folder(img_path)
            if "Blade_No." not in raw_leaf_root:
                fallback_dirs[raw_leaf_root] = fallback_dirs.get(raw_leaf_root, 0) + 1
            leaf_folder = raw_leaf_root
            
            # 2. 建立对应的归档目录
            specific_task_dir = os.path.join(tasks_root_dir, leaf_folder)
            os.makedirs(specific_task_dir, exist_ok=True)

            abs_path = os.path.abspath(img_path).replace('\\', '/')
            base_name = source_shortname(img_path)
            path_hash = hashlib.md5(abs_path.encode()).hexdigest()[:8]
            task_file = os.path.join(specific_task_dir, f"task_{base_name}_{path_hash}.json")

            current_fp = self._get_robust_fingerprint(img_path)

            # 2.5 内容注册表 — 基于文件内容哈希的身份溯源
            content_md5, is_new, conflicts = register_source_content(img_path, logger=logger)
            if is_new:
                content_new_count += 1
                if conflicts:
                    # 当前路径是新加入的, 且内容已在其他路径存在 → 真重复
                    content_dup_count += 1
                    content_conflicts.append((img_path, [c[0] for c in conflicts], content_md5))
                    logger.error(f"[内容冲突] 真重复! {os.path.basename(img_path)} 与已注册图片内容相同 ({content_md5[:16]}...), 跳过规划")
                    self._term("ERROR", f"[内容冲突] 真重复: {os.path.basename(img_path)} (内容哈希 {content_md5[:16]}...)")
                    continue  # 真重复 → 跳过本次规划

            # 假重复检测: 同名短名但不同内容 → 可能存在命名混淆
            sname = os.path.splitext(os.path.basename(img_path))[0]
            shortname_map.setdefault(sname, []).append((img_path, content_md5))

            # 3. 静默同步比对
            if current_fp is None:
                fingerprint_failures.append(img_path)
            elif os.path.exists(task_file):
                try:
                    with open(task_file, 'r', encoding='utf-8') as f:
                        old_data = json.load(f)
                    if old_data["metadata"]["fingerprint"].get("header_hash") == current_fp["header_hash"] and \
                       old_data["metadata"]["tile_config"].get("size") == self.tile_size and \
                       old_data["metadata"]["tile_config"].get("stride") == self.stride:
                        # 跳过前先校验JSON结构完整性
                        issues = self._validate_task_json(task_file)
                        if issues:
                            skip_issues[task_file] = issues
                            for issue in issues:
                                logger.warning(f"[跳过校验] {base_name}: {issue}")
                        logger.info(f"[跳过] {base_name} → 指纹未变，已有任务")
                        total_tiles_old = old_data.get("metadata", {}).get("total_tiles", 0)
                        current_entries[abs_path] = {
                            "json_path": task_file,
                            "fingerprint": current_fp,
                            "total_tiles": total_tiles_old,
                            "plan_time": old_data.get("metadata", {}).get("plan_time", "")
                        }
                        skip_count += 1
                        continue
                except Exception:
                    logger.warning(f"已有任务JSON损坏，将重新规划覆盖: {task_file}")

            # 4. 核心探测：寻找面积最大的 Page
            try:
                best_page = 0
                max_area = 0
                
                try:
                    probe = pyvips.Image.new_from_file(abs_path)
                    n_pages = probe.get("n-pages") if "n-pages" in probe.get_fields() else 1
                    del probe
                except Exception:
                    n_pages = 20
                    logger.warning(f"[探测] {base_name}: 无法读取n-pages，使用默认值20作为探测上限")

                failed_pages = 0
                for p in range(n_pages):
                    try:
                        temp_page = pyvips.Image.new_from_file(abs_path, page=p, access="random")
                        area = temp_page.width * temp_page.height
                        if area > max_area:
                            max_area = area
                            best_page = p
                        del temp_page
                    except Exception:
                        failed_pages += 1
                        continue
                if failed_pages > 0:
                    logger.info(f"[探测] {base_name}: {n_pages}页中{failed_pages}页加载失败（非图像页或格式不兼容）")
                
                # best_page 异常检测：标准金字塔全分辨率在 Page 0，非 0 说明 TIFF 不标准或 Page 0 损坏
                if best_page != 0:
                    logger.warning(f"⚠️ best_page={best_page}（非标准金字塔或 Page 0 损坏），请确认分辨率正确: {base_name}")

                # 5. 生成规划
                vips_img = pyvips.Image.new_from_file(abs_path, page=best_page, access="random")
                w, h = vips_img.width, vips_img.height
                
                xs, ys = self._get_coordinates(w), self._get_coordinates(h)

                logger.info(f"[锁定] {base_name} -> Page {best_page} ({w}x{h}) → {len(xs)*len(ys)} tiles → {leaf_folder}")
                total_tiles = len(xs) * len(ys)
                plan_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                task_group = {
                    "global_status": "pending",
                    "metadata": {
                        "source_path": abs_path,
                        "fingerprint": current_fp,
                        "plan_time": plan_time,
                        "full_size": [w, h],
                        "best_page": best_page,
                        "total_tiles": len(xs) * len(ys),
                        "tile_config": {"size": self.tile_size, "stride": self.stride},
                        "archive_folder": leaf_folder
                    },
                    "tasks": []
                }

                for r_idx, y in enumerate(ys):
                    for c_idx, x in enumerate(xs):
                        task_group["tasks"].append({
                            "task_id": f"{base_name}_r{r_idx:03d}_c{c_idx:03d}",
                            "offset": [int(x), int(y)],
                            "status": "pending"
                        })

                # 原子化写入，防止崩溃产生半截 JSON
                # 写入前记录文件是否存在（用于区分"再生"和"更新"）
                json_missing_before = not os.path.exists(task_file)
                task_tmp = task_file + ".tmp"
                with open(task_tmp, 'w', encoding='utf-8') as f:
                    json.dump(task_group, f, indent=2, ensure_ascii=False)
                os.replace(task_tmp, task_file)
                # 区分原因：首次新增 vs 再生(JSON曾被删) vs 更新(指纹变化)
                if abs_path in prev_state:
                    if json_missing_before:
                        logger.info(f"[生成-再生] {os.path.basename(task_file)} | JSON曾存在但被删除，重新生成 | source={abs_path} | page={best_page} | tiles={total_tiles}")
                        replanned_count += 1
                    else:
                        logger.info(f"[生成-更新] {os.path.basename(task_file)} | 源图指纹变化，覆盖旧规划 | source={abs_path} | page={best_page} | tiles={total_tiles}")
                        updated_count += 1
                else:
                    logger.info(f"[生成-新增] {os.path.basename(task_file)} | 首次规划 | source={abs_path} | page={best_page} | tiles={total_tiles}")
                    new_count += 1
                current_entries[abs_path] = {
                    "json_path": task_file,
                    "fingerprint": current_fp,
                    "total_tiles": total_tiles,
                    "plan_time": plan_time
                }

            except Exception as e:
                logger.error(f"[故障] {base_name}: {str(e)}", exc_info=True)
                error_count += 1
            finally:
                if 'vips_img' in locals(): del vips_img
                gc.collect()

        logger.info(f"==== 规划完成 ====")
        self._term("INFO", f"==== 规划完成 ====")
        logger.info(f"[汇总] 总计扫描: {len(img_files)} | 新增: {new_count} | 再生: {replanned_count} | 更新: {updated_count} | 跳过: {skip_count} | 故障: {error_count}")
        self._term("INFO", f"[汇总] 总计扫描: {len(img_files)} | 新增: {new_count} | 再生: {replanned_count} | 更新: {updated_count} | 跳过: {skip_count} | 故障: {error_count}")
        if content_new_count > 0 or content_dup_count > 0:
            logger.info(f"[内容注册] 新注册: {content_new_count} | 内容重复: {content_dup_count}")
            self._term("INFO", f"[内容注册] 新注册: {content_new_count} | 内容重复: {content_dup_count}")

        # 真重复报告 — 同一内容在多个路径
        if content_conflicts:
            logger.error("=" * 60)
            logger.error(f"⚠ 真重复冲突 ({len(content_conflicts)} 个) — 同一 TIFF 出现在多个位置:")
            self._term("ERROR", f"⚠ 真重复冲突: {len(content_conflicts)} 个图片内容重复, 已跳过规划")
            for cur_path, dup_paths, cm in content_conflicts:
                logger.error(f"  {os.path.basename(cur_path)} ({cm[:16]}...)")
                logger.error(f"    当前位置: {cur_path}")
                for dp in dup_paths:
                    logger.error(f"    已存在于: {dp}")
                self._term("ERROR", f"  {os.path.basename(cur_path)}: 与已注册图片内容相同 → 请手动删除重复文件或确认")
            logger.error("=" * 60)

        # 假重复检测 — 同名短名但不同内容
        false_conflicts = []
        for sname, entries in shortname_map.items():
            if len(entries) > 1:
                unique_hashes = set(e[1] for e in entries)
                if len(unique_hashes) > 1:  # 同名但不同内容 → 假重复
                    false_conflicts.append((sname, entries))
        if false_conflicts:
            logger.warning("=" * 60)
            logger.warning(f"⚠ 假重复警告 ({len(false_conflicts)} 组) — 同名文件但内容不同, 可能存在命名混淆:")
            self._term("WARNING", f"⚠ 假重复警告: {len(false_conflicts)} 组同名文件内容不同, 详见日志")
            for sname, entries in false_conflicts:
                logger.warning(f"  文件名: {sname}")
                for path, cm in entries:
                    logger.warning(f"    {path}  (内容: {cm[:16]}...)")
            logger.warning("建议: 检查以上文件是否被错误放置, 或是否应为不同文件名。")
            logger.warning("=" * 60)

        logger.info(f"[汇总] 任务JSON输出目录: {tasks_root_dir}")
        self._term("INFO", f"[汇总] 任务JSON输出目录: {tasks_root_dir}")
        if skip_issues:
            logger.warning(f"[汇总] 跳过JSON校验异常: {len(skip_issues)} 个JSON存在问题")
            self._term("WARNING", f"[汇总] 跳过JSON校验异常: {len(skip_issues)} 个JSON存在问题")
            for jp, issues in skip_issues.items():
                for issue in issues:
                    logger.warning(f"  {jp}: {issue}")
                    self._term("WARNING", f"  {jp}: {issue}")
        logger.info("")
        self._term("INFO", "")

        # 退路集中报告（不在循环中逐条穿插，避免被信息流淹没）
        if fingerprint_failures or fallback_dirs:
            logger.warning("==== 归档退路报告 ====")
            if fingerprint_failures:
                logger.warning(f"指纹读取失败（{len(fingerprint_failures)} 个文件，已强制重新规划）:")
                for fp in fingerprint_failures:
                    logger.warning(f"  {fp}")
            if fallback_dirs:
                total_fallback_files = sum(fallback_dirs.values())
                logger.warning(f"目录缺少 Blade_No.XX（{total_fallback_files} 个文件，归档精度降级）:")
                for dirname, count in sorted(fallback_dirs.items()):
                    logger.warning(f"  {dirname} → 1_Tasks_Queue/{dirname}/  ({count} 个文件)")
                logger.warning("建议: 为以上目录添加 Blade_No.XX 父目录以保证归档整洁。")

        # ==================== 输入输出对账（只读，不改任何文件）====================
        logger.info("==== 输入输出对账 ====")
        self._term("INFO", "==== 输入输出对账 ====")
        logger.info(f"源图总计: {len(img_files)} 张 (来自 {os.path.basename(input_dir)})")
        self._term("INFO", f"源图总计: {len(img_files)} 张 (来自 {os.path.basename(input_dir)})")

        # 读取所有已生成的 JSON，建立 source_path → JSON 文件 的映射
        json_source_map = {}  # {source_path: json_path}
        json_total_tiles = 0
        corrupted_json = []   # 损坏无法读取的 JSON
        duplicate_sources = []  # [(source_path, json_path_old, json_path_new)] 重复映射
        for root, _, files in os.walk(tasks_root_dir):
            if 'Error_Samples' in root.split(os.sep):
                continue
            for f in files:
                if not f.endswith('.json') or f.endswith('.tmp') or f == '.planner_state.json':
                    continue
                jp = os.path.join(root, f)
                try:
                    with open(jp, 'r', encoding='utf-8') as jf:
                        jd = json.load(jf)
                    sp = jd.get("metadata", {}).get("source_path", "")
                    tiles = jd.get("metadata", {}).get("total_tiles", 0)
                    if sp in json_source_map:
                        duplicate_sources.append((sp, json_source_map[sp], jp))
                    json_source_map[sp] = jp
                    json_total_tiles += tiles
                except Exception:
                    corrupted_json.append(jp)

        logger.info(f"任务JSON: {len(json_source_map)} 个可读 | 切块总计: {json_total_tiles} tiles")
        self._term("INFO", f"任务JSON: {len(json_source_map)} 个可读 | 切块总计: {json_total_tiles} tiles")
        if duplicate_sources:
            logger.warning(f"⚠️ 重复source_path ({len(duplicate_sources)} 组，一图多JSON，后者覆盖前者):")
            for sp, jp_old, jp_new in duplicate_sources:
                logger.warning(f"  {sp}")
                logger.warning(f"    先前: {jp_old}")
                logger.warning(f"    覆盖: {jp_new}")
        if corrupted_json:
            logger.warning(f"⚠️ 损坏JSON ({len(corrupted_json)} 个，无法读取，下次 Planner 运行时会自动重新规划覆盖):")
            for jp in corrupted_json:
                logger.warning(f"  {jp}")

        # 逐一比对：源图是否有对应 JSON
        missing_json = []
        for fp in img_files:
            abs_fp = os.path.abspath(fp).replace('\\', '/')
            if abs_fp not in json_source_map:
                missing_json.append(fp)

        if missing_json:
            logger.warning(f"❌ 缺少任务JSON ({len(missing_json)} 张源图):")
            for fp in missing_json:
                logger.warning(f"  {fp}")
        else:
            logger.info(f"✅ 全部 {len(img_files)} 张源图均有对应任务JSON")
            self._term("INFO", f"✅ 全部 {len(img_files)} 张源图均有对应任务JSON")

        # 额外 JSON（源图已删除但 JSON 还在）
        source_set = {os.path.abspath(fp).replace('\\', '/') for fp in img_files}
        unmatched_json = {sp: jp for sp, jp in json_source_map.items() if sp not in source_set}
        if unmatched_json:
            logger.warning(f"⚠️ 未溯源JSON ({len(unmatched_json)} 个，源图已不存在):")
            for sp, jp in unmatched_json.items():
                logger.warning(f"  {jp}")
                logger.warning(f"    曾指向: {sp}")

        # 汇总一行
        ok = len(img_files) - len(missing_json)
        logger.info(f"[对账] 源图{len(img_files)} → JSON可读{len(json_source_map)} | 匹配{ok} | 损坏{len(corrupted_json)} | 缺JSON{len(missing_json)} | 未溯源{len(unmatched_json)} | 重复{len(duplicate_sources)} | 故障{error_count}")
        self._term("INFO", f"[对账] 源图{len(img_files)} → JSON可读{len(json_source_map)} | 匹配{ok} | 损坏{len(corrupted_json)} | 缺JSON{len(missing_json)} | 未溯源{len(unmatched_json)} | 重复{len(duplicate_sources)} | 故障{error_count}")
        # ===================================================================

        # ==================== 数据完整性报告（写入独立日志，永久留存）====================
        integrity_path = os.path.join(
            self.integrity_log_dir,
            f"plan_{batch_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        try:
            with open(integrity_path, 'w', encoding='utf-8') as inf:
                inf.write(f"=== 数据完整性报告 | Planner | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                inf.write(f"源目录: {input_dir}\n")
                inf.write(f"输出目录: {tasks_root_dir}\n\n")
                inf.write(f"源图总数: {len(img_files)}\n")
                inf.write(f"任务JSON: {len(json_source_map)} 个可读 | 切块总计: {json_total_tiles}\n")
                inf.write(f"新增: {new_count} | 再生: {replanned_count} | 更新: {updated_count} | 跳过: {skip_count} | 故障: {error_count}\n\n")

                # 再生文件列表（提供溯源信息）
                if replanned_count > 0:
                    inf.write(f"[溯源] 重新生成 ({replanned_count} 个JSON，曾存在但被删除后重新规划):\n")
                    for abs_path, entry in current_entries.items():
                        if abs_path in prev_state:
                            prev_entry = prev_state[abs_path]
                            if not os.path.exists(prev_entry.get("json_path", "")):
                                inf.write(f"  再生: {os.path.basename(entry['json_path'])}\n")
                                inf.write(f"    源图: {abs_path}\n")
                                inf.write(f"    上次规划: {prev_entry.get('plan_time', '未知')}\n")
                                inf.write(f"    本次规划: {entry['plan_time']}\n")
                    inf.write("\n")

                if corrupted_json:
                    inf.write(f"[错误] 损坏JSON ({len(corrupted_json)} 个，下次Planner运行会自动重新规划覆盖):\n")
                    for jp in corrupted_json:
                        inf.write(f"  {jp}\n")
                    inf.write("\n")
                if fingerprint_failures:
                    inf.write(f"[警告] 指纹读取失败 ({len(fingerprint_failures)} 个):\n")
                    for fp in fingerprint_failures:
                        inf.write(f"  {fp}\n")
                    inf.write("\n")
                if fallback_dirs:
                    total_fb = sum(fallback_dirs.values())
                    inf.write(f"[警告] 目录缺少 Blade_No.XX ({total_fb} 个文件):\n")
                    for dn, cnt in sorted(fallback_dirs.items()):
                        inf.write(f"  {dn} → {dn}/ ({cnt} 个文件)\n")
                    inf.write("\n")
                if duplicate_sources:
                    inf.write(f"[错误] 重复source_path ({len(duplicate_sources)} 组，一图多JSON):\n")
                    for sp, jp_old, jp_new in duplicate_sources:
                        inf.write(f"  {sp}\n")
                        inf.write(f"    先前: {jp_old}\n")
                        inf.write(f"    覆盖: {jp_new}\n")
                    inf.write("\n")
                if skip_issues:
                    inf.write(f"[错误] 跳过JSON校验异常 ({len(skip_issues)} 个JSON存在问题):\n")
                    for jp, issues in skip_issues.items():
                        for issue in issues:
                            inf.write(f"  {jp}: {issue}\n")
                    inf.write("\n")
                if missing_json:
                    inf.write(f"[错误] 缺少任务JSON ({len(missing_json)} 张源图):\n")
                    for fp in missing_json:
                        inf.write(f"  {fp}\n")
                    inf.write("\n")
                if unmatched_json:
                    inf.write(f"[警告] 未溯源JSON ({len(unmatched_json)} 个，源图已删除):\n")
                    for sp, jp in unmatched_json.items():
                        inf.write(f"  {jp} → {sp}\n")
                    inf.write("\n")

                if not (fingerprint_failures or fallback_dirs or corrupted_json or missing_json or unmatched_json or duplicate_sources or skip_issues):
                    inf.write("结论: ✅ 数据完整，无异常。\n")
                else:
                    total_issues = len(corrupted_json) + len(missing_json) + len(unmatched_json) + len(duplicate_sources) + len(skip_issues)
                    inf.write(f"结论: ⚠️ 存在 {total_issues} 个数据问题（损坏{len(corrupted_json)} 缺JSON{len(missing_json)} 未溯源{len(unmatched_json)} 重复{len(duplicate_sources)} 校验异常{len(skip_issues)}），详见上方。\n")
            logger.info(f"[完整性报告] 已写入: {integrity_path}")
            self._term("INFO", f"[完整性报告] 已写入: {integrity_path}")
        except Exception:
            logger.warning("[完整性报告] 写入失败，但对账信息已打印在终端。")

        # 保存规划状态（用于下次运行时区分新增/再生/更新）
        self._save_planner_state(tasks_root_dir, current_entries, logger=logger)

if __name__ == "__main__":
    try:
        from .pipeline_naming import RAW_DIR, TASKS_DIR, RESEARCH_ROOT
    except ImportError:
        from pipeline_naming import RAW_DIR, TASKS_DIR, RESEARCH_ROOT
    INPUT_PATH = RAW_DIR
    QUEUE_PATH = TASKS_DIR

    planner = VSITaskPlanner(tile_size=800, research_root=RESEARCH_ROOT)
    planner.plan(INPUT_PATH, QUEUE_PATH)