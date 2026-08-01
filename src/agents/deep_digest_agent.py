import os
import gc
import time
import json
import traceback
from pathlib import Path
from typing import List, Dict, Optional, TypedDict, Callable
from loguru import logger


class DigestState(TypedDict, total=False):
    book_info: Dict
    chapters: List[Dict]
    chapter_segments: Dict[int, List[Dict]]
    segment_reports: List[Dict]
    chapter_reports: List[Dict]
    group_summaries: List[Dict]
    review_data: Optional[Dict]
    final_report: Optional[Dict]
    errors: List[str]
    progress: float
    current_stage: str
    stage_progress: float
    chain_log: List[Dict]
    analysis_mode: str                       # "standard" | "auto"
    custom_report_structure: Optional[Dict]  # 自主解读的自定义结构


class DeepDigestAgent:
    def __init__(
        self,
        llm_manager,
        config,
        progress_callback: Optional[Callable[[float, str, str], None]] = None
    ):
        self.llm_manager = llm_manager
        self.config = config
        self.progress_callback = progress_callback

        self._workflow = None
        self._build_workflow()

        logger.info("DeepDigestAgent 初始化完成（纯大模型模式）")

    def _init_output_dir(self, book_title: str) -> Path:
        output_dir = Path(self.config.project_root) / "output" / book_title
        self._dirs = {
            "root": output_dir,
            "segments": output_dir / "01_segments",
            "chapters": output_dir / "02_chapters",
            "groups": output_dir / "03_groups",
            "final": output_dir / "04_final",
            "sections": output_dir / "04_final" / "sections",
        }
        for d in self._dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        logger.info(f"输出目录已初始化: {output_dir}")
        return output_dir

    def _save_json(self, data: Dict, filepath: Path):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_text(self, content: str, filepath: Path):
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

    def _load_json(self, filepath: Path) -> Optional[Dict]:
        if filepath.exists():
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def _has_cache(self, filepath: Path) -> bool:
        return filepath.exists()

    def _report_progress(self, progress: float, stage: str, message: str):
        if self.progress_callback:
            try:
                self.progress_callback(progress, stage, message)
            except Exception as e:
                logger.error(f"进度回调失败: {e}")

    def _log_chain_event(self, state: DigestState, event_type: str, message: str, details: Dict = None):
        event = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": event_type,
            "message": message,
            "details": details or {}
        }

        if "chain_log" in state:
            state["chain_log"].append(event)

        logger.info(f"[链路] {event_type}: {message}")

    def _build_workflow(self):
        from langgraph.graph import StateGraph, END

        workflow = StateGraph(DigestState)

        workflow.add_node("prepare", self._node_prepare)
        workflow.add_node("segment", self._node_segment)
        workflow.add_node("segment_analyze", self._node_segment_analyze)
        workflow.add_node("review_search", self._node_review_search)
        workflow.add_node("chapter_fuse", self._node_chapter_fuse)
        workflow.add_node("group_fuse", self._node_group_fuse)
        workflow.add_node("final_assembly", self._node_final_assembly)

        workflow.set_entry_point("prepare")
        workflow.add_edge("prepare", "segment")
        workflow.add_edge("segment", "segment_analyze")
        workflow.add_edge("segment_analyze", "review_search")
        workflow.add_edge("review_search", "chapter_fuse")
        workflow.add_edge("chapter_fuse", "group_fuse")
        workflow.add_edge("group_fuse", "final_assembly")
        workflow.add_edge("final_assembly", END)

        from langgraph.checkpoint.memory import MemorySaver
        checkpointer = MemorySaver()
        self._workflow = workflow.compile(checkpointer=checkpointer)

        logger.info("Agent 工作流构建完成")

    def run(self, book_info: Dict, analysis_mode: str = "standard") -> Dict:
        book_title = book_info.get("title", "unknown_book")
        self._init_output_dir(book_title)

        # 规范化解读模式
        if analysis_mode not in ("standard", "auto"):
            logger.warning(f"未知的解读模式: {analysis_mode}，回退到 standard")
            analysis_mode = "standard"
        self.analysis_mode = analysis_mode
        logger.info(f"解读模式: {analysis_mode}")

        book_info_file = self._dirs["root"] / "book_info.json"
        self._save_json(book_info, book_info_file)

        initial_state: DigestState = {
            "book_info": book_info,
            "chapters": book_info.get("chapters", []),
            "chapter_segments": {},
            "segment_reports": [],
            "chapter_reports": [],
            "group_summaries": [],
            "final_report": None,
            "errors": [],
            "progress": 0.0,
            "current_stage": "start",
            "stage_progress": 0.0,
            "chain_log": [],
            "analysis_mode": analysis_mode,
            "custom_report_structure": None
        }

        config = {"configurable": {"thread_id": "deepdigest-session"}}

        result = self._workflow.invoke(initial_state, config)

        chain_log_file = self._dirs["root"] / "chain_log.json"
        self._save_json(result.get("chain_log", []), chain_log_file)

        return {
            "success": len(result.get("errors", [])) == 0 or result.get("progress", 0) > 0.5,
            "final_report": result.get("final_report"),
            "chapter_reports": result.get("chapter_reports", []),
            "group_summaries": result.get("group_summaries", []),
            "errors": result.get("errors", []),
            "progress": result.get("progress", 1.0),
            "chain_log": result.get("chain_log", []),
            "output_dir": str(self._dirs["root"]),
            "analysis_mode": analysis_mode
        }

    def _node_prepare(self, state: DigestState) -> Dict:
        logger.info("=== 阶段1: 准备工作 ===")
        self._report_progress(0.0, "准备", "正在初始化处理环境...")

        book_info = state["book_info"]
        chapters = state.get("chapters", [])

        chain_log = list(state.get("chain_log", []))
        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_start",
            "message": "开始准备工作",
            "details": {"book_title": book_info.get("title", "Unknown"), "chapter_count": len(chapters)}
        })

        if len(chapters) == 0:
            logger.warning("书籍没有可处理的章节")
            self._report_progress(1.0, "完成", "书籍没有可处理的章节")
            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "error",
                "message": "书籍没有可处理的章节",
                "details": {}
            })
            return {
                "errors": ["书籍没有可处理的章节"],
                "progress": 1.0,
                "current_stage": "error",
                "stage_progress": 1.0,
                "chain_log": chain_log
            }

        logger.info(f"准备处理书籍: {book_info.get('title', 'Unknown')}, 章节数: {len(chapters)}")
        self._report_progress(0.02, "准备", "初始化完成")

        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_complete",
            "message": "准备工作完成",
            "details": {}
        })

        return {
            "progress": 0.05,
            "current_stage": "准备完成",
            "stage_progress": 1.0,
            "chain_log": chain_log
        }

    def _node_segment(self, state: DigestState) -> Dict:
        logger.info("=== 阶段2: 章节分段 ===")

        chapters = state["chapters"]
        chain_log = list(state.get("chain_log", []))
        errors = list(state.get("errors", []))

        from src.core.document_parser import DocumentParser
        parser = DocumentParser(cache_dir=str(self.config.cache_dir))

        chapter_segments = {}
        total_segments = 0
        max_chars = getattr(self.config, 'segment_max_chars', 2000)

        self._report_progress(0.02, "文档分段", f"开始分段，共 {len(chapters)} 个章节待处理")

        for i, chapter in enumerate(chapters):
            segments = parser.split_chapter_into_segments(chapter["content"], max_segment_chars=max_chars)
            chapter_segments[chapter["id"]] = segments
            total_segments += len(segments)
            self._report_progress(
                0.02 + (i + 1) / len(chapters) * 0.06,
                "文档分段",
                f"正在分段 [{i+1}/{len(chapters)}]: {chapter['title']} → {len(segments)} 个片段"
            )

        logger.info(f"分段完成: {len(chapters)} 章, 共 {total_segments} 个片段")

        segments_file = self._dirs["root"] / "segments.json"
        segments_to_save = {str(k): v for k, v in chapter_segments.items()}
        self._save_json(segments_to_save, segments_file)

        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_complete",
            "message": f"章节分段完成，共 {total_segments} 个片段",
            "details": {"total_segments": total_segments}
        })

        self._report_progress(0.08, "分段", f"分段完成: {total_segments} 个片段")

        return {
            "chapter_segments": chapter_segments,
            "errors": errors,
            "progress": 0.1,
            "current_stage": "分段完成",
            "stage_progress": 1.0,
            "chain_log": chain_log
        }

    def _node_segment_analyze(self, state: DigestState) -> Dict:
        logger.info("=== 阶段3: 片段分析 ===")

        chapters = state["chapters"]
        chapter_segments = state.get("chapter_segments", {})
        book_title = state["book_info"].get("title", "Unknown")
        chain_log = list(state.get("chain_log", []))
        errors = list(state.get("errors", []))

        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_start",
            "message": "开始片段分析",
            "details": {}
        })

        all_segment_reports = []
        total_segments = sum(len(segs) for segs in chapter_segments.values())
        processed = 0

        for chapter in chapters:
            chapter_id = chapter["id"]
            chapter_title = chapter["title"]
            segments = chapter_segments.get(chapter_id, [])

            for seg in segments:
                processed += 1
                segment_file = self._dirs["segments"] / f"segment_{chapter_id}_{seg['id']}.json"

                cached = self._load_json(segment_file)
                if cached and cached.get("report"):
                    all_segment_reports.append({
                        "chapter_id": chapter_id,
                        "chapter_title": chapter_title,
                        "segment_id": seg["id"],
                        "segment_content": seg["content"][:500],
                        "report": cached["report"],
                        "report_length": cached.get("report_length", len(cached["report"]))
                    })
                    self._report_progress(
                        0.1 + processed / max(total_segments, 1) * 0.4,
                        "片段分析",
                        f"跳过已缓存片段 {processed}/{total_segments}: {chapter_title} - 片段{seg['id']}"
                    )
                    continue

                self._report_progress(
                    0.1 + processed / max(total_segments, 1) * 0.4,
                    "片段分析",
                    f"正在分析片段 {processed}/{total_segments}: {chapter_title} - 片段{seg['id']}"
                )

                try:
                    report = self.llm_manager.analyze_segment(
                        segment_content=seg["content"],
                        segment_index=seg["id"],
                        chapter_title=chapter_title,
                        book_title=book_title,
                        total_segments=len(segments)
                    )

                    all_segment_reports.append({
                        "chapter_id": chapter_id,
                        "chapter_title": chapter_title,
                        "segment_id": seg["id"],
                        "segment_content": seg["content"][:500],
                        "report": report,
                        "report_length": len(report)
                    })

                    segment_file = self._dirs["segments"] / f"segment_{chapter_id}_{seg['id']}.json"
                    self._save_json({
                        "chapter_id": chapter_id,
                        "chapter_title": chapter_title,
                        "segment_id": seg["id"],
                        "segment_content": seg["content"],
                        "report": report,
                        "report_length": len(report),
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                    }, segment_file)

                    chain_log.append({
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "type": "segment_complete",
                        "message": f"片段分析完成: {chapter_title} - 片段{seg['id']}",
                        "details": {"report_length": len(report)}
                    })

                except Exception as e:
                    logger.error(f"片段分析失败 [{chapter_title} 片段{seg['id']}]: {e}")
                    chain_log.append({
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "type": "segment_error",
                        "message": f"片段分析失败: {chapter_title} - 片段{seg['id']}",
                        "details": {"error": str(e)}
                    })
                    errors.append(f"片段分析失败 [{chapter_title} 片段{seg['id']}]: {str(e)}")

        logger.info(f"片段分析完成，成功 {len(all_segment_reports)}/{total_segments}")

        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_complete",
            "message": f"片段分析完成，共 {len(all_segment_reports)} 份",
            "details": {"success_count": len(all_segment_reports), "total_count": total_segments}
        })

        self._report_progress(0.5, "片段分析完成", f"已生成 {len(all_segment_reports)} 份片段报告")

        return {
            "segment_reports": all_segment_reports,
            "errors": errors,
            "progress": 0.5,
            "current_stage": "片段分析完成",
            "stage_progress": 1.0,
            "chain_log": chain_log
        }

    def _node_review_search(self, state: DigestState) -> Dict:
        logger.info("=== 阶段4: 评论检索 ===")

        book_title = state["book_info"].get("title", "Unknown")
        book_author = state["book_info"].get("author", "")
        chain_log = list(state.get("chain_log", []))
        errors = list(state.get("errors", []))

        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_start",
            "message": "开始评论检索",
            "details": {"book_title": book_title, "book_author": book_author}
        })

        review_file = self._dirs["root"] / "review_data.json"

        # 缓存检查：评论检索与解读模式无关，标准/自主模式共享同一份评论数据，
        # 已检索过则直接复用，避免重复 LLM 调用
        cached = self._load_json(review_file)
        if cached and (cached.get("author_bio") or cached.get("known_reviews") or cached.get("search_queries")):
            review_data = cached
            known_count = len(review_data.get("known_reviews", []))
            author_name = review_data.get("author_bio", {}).get("name", "未知")
            logger.info(f"评论检索缓存命中，跳过 LLM 调用: {known_count} 条评论，作者：{author_name}")
            self._report_progress(
                0.55,
                "评论检索",
                f"评论检索缓存命中（与解读模式无关，复用已有结果）。{known_count} 条评论，作者：{author_name}。下一步：章节融合"
            )
            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "stage_skip",
                "message": f"评论检索缓存命中，复用已有结果: {known_count} 条评论",
                "details": {"known_reviews_count": known_count, "author": author_name}
            })
            return {
                "review_data": review_data,
                "errors": errors,
                "progress": 0.55,
                "current_stage": "评论检索完成(缓存)",
                "stage_progress": 1.0,
                "chain_log": chain_log
            }

        self._report_progress(0.50, "评论检索", f"正在检索《{book_title}》的专家评论和读者评价...")

        review_data = None
        try:
            review_data = self.llm_manager.search_book_reviews(
                book_title=book_title,
                book_author=book_author
            )

            self._save_json(review_data, review_file)

            known_count = len(review_data.get("known_reviews", []))
            author_name = review_data.get("author_bio", {}).get("name", "未知")

            self._report_progress(
                0.55,
                "评论检索",
                f"评论检索完成。已收集 {known_count} 条评论，作者：{author_name}。下一步：章节融合"
            )

            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "stage_complete",
                "message": f"评论检索完成: {known_count} 条评论，作者：{author_name}",
                "details": {"known_reviews_count": known_count, "author": author_name}
            })

            logger.info(f"评论检索完成: {known_count} 条评论，作者：{author_name}")

        except Exception as e:
            logger.warning(f"评论检索失败（不影响主流程）: {e}")
            errors.append(f"评论检索失败: {e}")
            self._report_progress(0.55, "评论检索", f"评论检索失败（不影响主流程）: {str(e)[:100]}。继续章节融合")

            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "stage_error",
                "message": f"评论检索失败（跳过）: {str(e)[:100]}",
                "details": {}
            })

        return {
            "review_data": review_data,
            "errors": errors,
            "progress": 0.55,
            "current_stage": "评论检索完成",
            "stage_progress": 1.0,
            "chain_log": chain_log
        }

    @staticmethod
    def _wrap_single_segment_as_chapter(segment_report: str, chapter_title: str, book_title: str) -> str:
        """将单片段报告包装为章节报告格式，添加章节级上下文，使其更完整。"""
        # 直接复用片段报告（片段报告已包含主旨句、主题词、关键词等章节级要素）
        # 如果报告较短（<400字），添加章节引导语
        if len(segment_report) < 300:
            return (
                f"《{book_title}》{chapter_title}深度解读：\n\n"
                f"{segment_report}"
            )
        return segment_report

    def _node_chapter_fuse(self, state: DigestState) -> Dict:
        logger.info("=== 阶段5: 章节融合 ===")

        chapters = state["chapters"]
        segment_reports = state.get("segment_reports", [])
        book_title = state["book_info"].get("title", "Unknown")
        chain_log = list(state.get("chain_log", []))
        errors = list(state.get("errors", []))

        self._report_progress(0.55, "章节融合", f"开始章节融合，共 {len(chapters)} 个章节，{len(segment_reports)} 份片段报告待融合")

        if not segment_reports:
            logger.warning("没有片段报告可供融合")
            self._report_progress(0.55, "章节融合", "没有片段报告可供融合")
            return {
                "chapter_reports": [],
                "errors": errors,
                "progress": 0.55,
                "current_stage": "跳过",
                "stage_progress": 0.0,
                "chain_log": chain_log
            }

        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_start",
            "message": "开始章节融合",
            "details": {}
        })

        chapter_groups = {}
        for sr in segment_reports:
            cid = sr["chapter_id"]
            if cid not in chapter_groups:
                chapter_groups[cid] = []
            chapter_groups[cid].append(sr)

        chapter_reports = []
        total_chapters = len(chapters)

        for chapter in chapters:
            chapter_id = chapter["id"]
            chapter_title = chapter["title"]
            segment_reports_for_chapter = chapter_groups.get(chapter_id, [])

            if not segment_reports_for_chapter:
                continue

            chapter_file = self._dirs["chapters"] / f"chapter_{chapter_id}.json"
            cached = self._load_json(chapter_file)
            if cached and cached.get("report"):
                chapter_reports.append({
                    "chapter_id": chapter_id,
                    "chapter_title": chapter_title,
                    "report": cached["report"],
                    "report_length": cached.get("report_length", len(cached["report"]))
                })
                self._report_progress(
                    0.55 + len(chapter_reports) / max(total_chapters, 1) * 0.15,
                    "章节融合",
                    f"跳过已缓存章节 [{len(chapter_reports)}/{total_chapters}]: {chapter_title}"
                )
                continue

            num_segments = len(segment_reports_for_chapter)
            self._report_progress(
                0.55 + len(chapter_reports) / max(total_chapters, 1) * 0.15,
                "章节融合",
                f"正在融合章节 [{len(chapter_reports)+1}/{total_chapters}]: {chapter_title}，该章节包含 {num_segments} 个片段"
            )

            try:
                segment_texts = [sr["report"] for sr in segment_reports_for_chapter]

                if num_segments == 1 and len(segment_texts[0]) >= 400:
                    # 单片段且报告已足够完整，直接复用，跳过 LLM 融合
                    # 给片段报告加上章节级的上下文包装，使其更适合作为章节报告
                    segment_report = segment_texts[0]
                    report = self._wrap_single_segment_as_chapter(
                        segment_report, chapter_title, book_title
                    )
                    logger.info(f"章节 [{chapter_title}] 仅含 1 个片段且报告足够完整 ({len(segment_texts[0])}字)，跳过融合")
                    chain_log.append({
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "type": "chapter_skip_fuse",
                        "message": f"跳过章节融合: {chapter_title} (单片段直接复用)",
                        "details": {"segments": 1, "report_length": len(segment_texts[0])}
                    })
                else:
                    report = self.llm_manager.fuse_segments_into_chapter(
                        segment_reports=segment_texts,
                        chapter_title=chapter_title,
                        book_title=book_title,
                        chapter_index=chapter_id,
                        total_chapters=total_chapters
                    )

                chapter_reports.append({
                    "chapter_id": chapter_id,
                    "chapter_title": chapter_title,
                    "report": report,
                    "report_length": len(report)
                })

                chapter_file = self._dirs["chapters"] / f"chapter_{chapter_id}.json"
                self._save_json({
                    "chapter_id": chapter_id,
                    "chapter_title": chapter_title,
                    "report": report,
                    "report_length": len(report),
                    "segments_used": len(segment_texts),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }, chapter_file)

                chain_log.append({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "type": "chapter_report_complete",
                    "message": f"章节融合完成: {chapter_title}",
                    "details": {"report_length": len(report), "segments_used": len(segment_texts)}
                })

            except Exception as e:
                logger.error(f"章节融合失败 [{chapter_title}]: {e}")
                chain_log.append({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "type": "chapter_report_error",
                    "message": f"章节融合失败: {chapter_title}",
                    "details": {"error": str(e)}
                })
                errors.append(f"章节 [{chapter_title}] 融合失败: {str(e)}")

        logger.info(f"章节融合完成，成功 {len(chapter_reports)}/{total_chapters}")

        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_complete",
            "message": f"章节融合完成，共 {len(chapter_reports)} 份",
            "details": {"success_count": len(chapter_reports), "total_count": total_chapters}
        })

        self._report_progress(0.7, "章节融合完成", f"已生成 {len(chapter_reports)} 份章节报告")

        return {
            "chapter_reports": chapter_reports,
            "errors": errors,
            "progress": 0.7,
            "current_stage": "章节融合完成",
            "stage_progress": 1.0,
            "chain_log": chain_log
        }

    def _node_group_fuse(self, state: DigestState) -> Dict:
        logger.info("=== 阶段6: 分组融合 ===")

        chapter_reports = state.get("chapter_reports", [])
        book_title = state["book_info"].get("title", "Unknown")
        chain_log = list(state.get("chain_log", []))
        errors = list(state.get("errors", []))

        if not chapter_reports:
            logger.warning("没有章节报告可供分组")
            self._report_progress(0.75, "分组", "没有章节报告可供分组")
            return {
                "group_summaries": [],
                "errors": errors,
                "progress": 0.75,
                "current_stage": "跳过",
                "stage_progress": 0.0,
                "chain_log": chain_log
            }

        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_start",
            "message": "开始分组融合",
            "details": {}
        })

        group_size = 5
        groups = [chapter_reports[i:i + group_size] for i in range(0, len(chapter_reports), group_size)]

        logger.info(f"准备生成 {len(groups)} 个分组综述")

        new_summaries = []

        for i, group in enumerate(groups):
            chapter_titles = [cr["chapter_title"] for cr in group]

            group_file = self._dirs["groups"] / f"group_{i+1}.json"
            cached = self._load_json(group_file)
            if cached and cached.get("summary"):
                new_summaries.append({
                    "group_index": i + 1,
                    "summary": cached["summary"],
                    "chapter_count": cached.get("chapter_count", len(group)),
                    "summary_length": cached.get("summary_length", len(cached["summary"]))
                })
                self._report_progress(
                    0.70 + (i + 1) / len(groups) * 0.1,
                    "分组融合",
                    f"跳过已缓存分组 [{i+1}/{len(groups)}]"
                )
                continue

            self._report_progress(
                0.70 + (i + 1) / len(groups) * 0.1,
                "分组融合",
                f"正在生成分组综述 [{i+1}/{len(groups)}]: 包含 {len(group)} 个章节 ({', '.join(chapter_titles[:3])}{'...' if len(chapter_titles) > 3 else ''})"
            )

            try:
                summary = self.llm_manager.fuse_chapters_into_group(
                    chapter_reports=group,
                    group_index=i + 1,
                    book_title=book_title
                )

                new_summaries.append({
                    "group_index": i + 1,
                    "summary": summary,
                    "chapter_count": len(group),
                    "summary_length": len(summary)
                })

                group_file = self._dirs["groups"] / f"group_{i+1}.json"
                self._save_json({
                    "group_index": i + 1,
                    "summary": summary,
                    "chapter_count": len(group),
                    "summary_length": len(summary),
                    "chapters_included": [cr["chapter_title"] for cr in group],
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }, group_file)

                chain_log.append({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "type": "group_summary_complete",
                    "message": f"分组综述完成: 第 {i+1} 组",
                    "details": {"summary_length": len(summary)}
                })

            except Exception as e:
                logger.error(f"分组综述生成失败 [组{i+1}]: {e}")
                chain_log.append({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "type": "group_summary_error",
                    "message": f"分组综述失败: 第 {i+1} 组",
                    "details": {"error": str(e)}
                })
                errors.append(f"分组[{i+1}]综述失败: {str(e)}")

        all_summaries = new_summaries
        logger.info(f"分组融合完成，共 {len(all_summaries)} 组")

        chain_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "stage_complete",
            "message": f"分组融合完成，共 {len(all_summaries)} 组",
            "details": {"group_count": len(all_summaries)}
        })

        self._report_progress(0.85, "分组完成", f"已生成 {len(all_summaries)} 份分组综述")

        return {
            "group_summaries": all_summaries,
            "errors": errors,
            "progress": 0.85,
            "current_stage": "分组完成",
            "stage_progress": 1.0,
            "chain_log": chain_log
        }

    def _generate_auto_report(
        self,
        summaries: List[str],
        book_title: str,
        book_author: str,
        total_chapters: int,
        review_data: Optional[Dict],
        auto_structure_file: Path,
        chain_log: List[Dict]
    ) -> Dict:
        """自主解读模式：Step 1 生成/加载结构，Step 2 按结构生成报告。"""
        # Step 1: 结构生成（带缓存）
        custom_structure = None
        if self._has_cache(auto_structure_file):
            cached_structure = self._load_json(auto_structure_file)
            if cached_structure and cached_structure.get("report_structure"):
                logger.info("自主解读结构缓存命中，跳过结构生成")
                custom_structure = cached_structure
                chain_log.append({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "type": "auto_structure_cache",
                    "message": "自主解读结构缓存命中",
                    "details": {"sections": len(custom_structure["report_structure"])}
                })

        if custom_structure is None:
            self._report_progress(0.80, "最终报告", "自主解读：正在生成解读结构（让大模型自主决定分析角度）")
            custom_structure = self.llm_manager.generate_report_structure(
                group_summaries=summaries,
                book_title=book_title,
                book_author=book_author,
                total_chapters=total_chapters,
                review_data=review_data
            )
            # 保存结构定义（断点续传关键）
            self._save_json(custom_structure, auto_structure_file)
            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "auto_structure_generated",
                "message": f"自主解读结构生成完成: {custom_structure.get('report_subtitle', '')}",
                "details": {
                    "subtitle": custom_structure.get("report_subtitle", ""),
                    "sections": len(custom_structure.get("report_structure", [])),
                    "rationale": custom_structure.get("rationale", "")
                }
            })

        # Step 2: 按自定义结构生成报告
        self._report_progress(0.82, "最终报告", f"自主解读：按自定义结构生成报告（{len(custom_structure['report_structure'])} 个章节）")
        final_report = self.llm_manager.generate_auto_report_in_sections(
            group_summaries=summaries,
            book_title=book_title,
            book_author=book_author,
            total_chapters=total_chapters,
            custom_structure=custom_structure,
            review_data=review_data,
            progress_callback=lambda p, s, m: self._report_progress(
                0.82 + p * 0.15,
                f"自主解读·{s}",
                m
            )
        )
        return final_report

    def _node_final_assembly(self, state: DigestState) -> Dict:
        logger.info("=== 阶段7: 最终报告生成 ===")

        summaries = [gs["summary"] for gs in state.get("group_summaries", [])]
        review_data = state.get("review_data")
        book_title = state["book_info"].get("title", "Unknown")
        book_author = state["book_info"].get("author", "Unknown")
        total_chapters = len(state["chapters"])
        chain_log = list(state.get("chain_log", []))
        errors = list(state.get("errors", []))
        analysis_mode = state.get("analysis_mode", "standard")

        # 文件命名按模式区分
        mode_suffix = "auto" if analysis_mode == "auto" else "standard"
        report_md_file = self._dirs["final"] / f"final_report_{mode_suffix}.md"
        report_json_file = self._dirs["final"] / f"final_report_{mode_suffix}.json"
        auto_structure_file = self._dirs["final"] / "auto_structure.json"

        if not summaries:
            logger.warning("没有分组综述可供组装")
            self._report_progress(1.0, "完成", "没有分组综述可供组装")
            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "error",
                "message": "没有分组综述可供组装",
                "details": {}
            })
            return {
                "final_report": {
                    "book_title": book_title,
                    "report_content": "由于处理过程中出现错误，无法生成完整报告。",
                    "report_chars": 0,
                    "errors": errors
                },
                "progress": 1.0,
                "current_stage": "完成",
                "stage_progress": 0.0,
                "chain_log": chain_log
            }

        try:
            # 缓存检查：按模式专属文件名
            if self._has_cache(report_md_file):
                existing_content = report_md_file.read_text(encoding="utf-8")
                if len(existing_content) > 500:
                    logger.info(f"[{mode_suffix}] 最终报告已存在，跳过生成")
                    self._report_progress(0.95, "最终报告", "检测到已有完整报告，跳过生成")
                    chain_log.append({
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "type": "stage_skip",
                        "message": f"最终报告已存在({mode_suffix})，跳过",
                        "details": {"mode": mode_suffix}
                    })
                    existing_json = self._load_json(report_json_file) or {}
                    return {
                        "final_report": {
                            "book_title": book_title,
                            "report_content": existing_content,
                            "report_chars": len(existing_content),
                            "structure": existing_json.get("structure", {}),
                            "analysis_mode": mode_suffix
                        },
                        "progress": 1.0,
                        "current_stage": "完成(缓存)",
                        "stage_progress": 1.0,
                        "chain_log": chain_log
                    }

            mode_label = "自主解读" if analysis_mode == "auto" else "标准解读"
            self._report_progress(0.80, "最终报告", f"开始生成最终报告（{mode_label}模式），共 {len(summaries)} 个分组摘要，已整合专家评论")

            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "stage_start",
                "message": f"开始最终报告组装（{mode_label}）",
                "details": {
                    "summary_count": len(summaries),
                    "has_review": review_data is not None,
                    "mode": mode_suffix
                }
            })

            if analysis_mode == "auto":
                final_report = self._generate_auto_report(
                    summaries=summaries,
                    book_title=book_title,
                    book_author=book_author,
                    total_chapters=total_chapters,
                    review_data=review_data,
                    auto_structure_file=auto_structure_file,
                    chain_log=chain_log
                )
            else:
                final_report = self.llm_manager.generate_full_report_in_sections(
                    group_summaries=summaries,
                    book_title=book_title,
                    book_author=book_author,
                    total_chapters=total_chapters,
                    review_data=review_data,
                    progress_callback=lambda p, s, m: self._report_progress(
                        0.80 + p * 0.15,
                        f"最终报告·{s}",
                        m
                    )
                )

            # 保存各章节 JSON（按模式后缀区分）
            structure = final_report.get("structure", {})
            if analysis_mode == "auto":
                for sid, sec_data in structure.items():
                    sec_file = self._dirs["sections"] / f"{sid}_auto.json"
                    self._save_json({
                        "name": sid,
                        "title": sec_data.get("title", ""),
                        "angle": sec_data.get("angle", ""),
                        "content": sec_data.get("content", ""),
                        "char_count": sec_data.get("char_count", 0),
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                    }, sec_file)
            else:
                sections_config = ["preface", "chapter_analysis", "concept_system", "logic_critique", "conflict_analysis", "conclusion"]
                for section_name in sections_config:
                    if section_name in structure:
                        sec_data = structure[section_name]
                        sec_file = self._dirs["sections"] / f"{section_name}_standard.json"
                        self._save_json({
                            "name": section_name,
                            "title": sec_data.get("title", ""),
                            "content": sec_data.get("content", ""),
                            "char_count": sec_data.get("char_count", 0),
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                        }, sec_file)

            self._save_text(final_report.get("report_content", ""), report_md_file)
            self._save_json(final_report, report_json_file)

            report_chars = final_report.get('report_chars', 0)
            logger.info(f"[{mode_suffix}] 最终报告生成完成，字数: {report_chars}")

            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "stage_complete",
                "message": f"最终报告生成完成（{mode_label}），字数: {report_chars}",
                "details": {"report_chars": report_chars, "mode": mode_suffix}
            })

            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "complete",
                "message": "DeepDigest 处理完成",
                "details": {
                    "book_title": book_title,
                    "total_chapters": total_chapters,
                    "report_chars": report_chars,
                    "mode": mode_suffix,
                    "total_time": time.strftime("%Y-%m-%d %H:%M:%S")
                }
            })

            gc.collect()

            self._report_progress(1.0, "完成", f"报告生成完成（{mode_label}），共 {report_chars} 字")

            return {
                "final_report": final_report,
                "progress": 1.0,
                "current_stage": "完成",
                "stage_progress": 1.0,
                "chain_log": chain_log
            }

        except Exception as e:
            logger.error(f"最终报告组装失败: {e}")
            chain_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "type": "error",
                "message": f"最终报告组装失败: {str(e)}",
                "details": {"traceback": traceback.format_exc()}
            })
            errors.append(f"最终报告组装失败: {str(e)}")

            self._report_progress(1.0, "错误", f"报告生成失败: {str(e)}")

            return {
                "final_report": {
                    "book_title": book_title,
                    "report_content": "报告生成失败，请检查日志获取详细错误信息。",
                    "report_chars": 0,
                    "errors": errors
                },
                "errors": errors,
                "progress": 1.0,
                "current_stage": "错误",
                "stage_progress": 0.0,
                "chain_log": chain_log
            }
