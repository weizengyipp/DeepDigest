import os
import json
import re
import time
from typing import List, Dict, Optional, Callable
from loguru import logger


class PromptExceedsLimitError(Exception):
    """提示词预计超过模型上下文上限时抛出"""
    pass


def _is_retryable_exception(exc: Exception) -> bool:
    """判断异常是否为可重试的临时性错误（网络/超时/限流/服务器内部错误）。
    非临时性错误（认证失败、参数错误等）不重试，避免浪费时间。"""
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    exc_str = str(exc).lower()
    retryable_keywords = [
        'timeout', 'timed out', 'connection', 'connect',
        'rate limit', '429', '500', '502', '503', '504',
        'temporary', 'overloaded', 'service unavailable',
        'internal server error', 'gateway'
    ]
    return any(kw in exc_str for kw in retryable_keywords)


class LLMManager:
    def __init__(
        self,
        api_key: str,
        api_url: str,
        model: str,
        embedding_model: str = "embedding-3",
        max_context_tokens: int = 128000,
        token_limit_callback: Optional[Callable[[int, int], bool]] = None
    ):
        self.api_key = api_key
        self.api_url = api_url.rstrip("/")
        self.model = model
        self.embedding_model = embedding_model
        self.max_context_tokens = max_context_tokens
        self.token_limit_callback = token_limit_callback

        self._client = None
        self._init_client()
        logger.info(f"LLMManager 初始化完成，模型: {model}, 上下文上限: {max_context_tokens} tokens")

    def _init_client(self):
        try:
            from zhipuai import ZhipuAI
            self._client = ZhipuAI(api_key=self.api_key)
            logger.info("ZhipuAI 客户端初始化成功")
        except ImportError:
            logger.warning("zhipuai SDK 未安装，尝试使用 requests 方式调用")
            self._client = None

    @staticmethod
    def _estimate_tokens(messages: List[Dict]) -> tuple:
        """估算 messages 的 token 数和字符数。
        保守估计：1.5 tokens/字符（中英文混合的上限估计）。"""
        total_chars = 0
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, str):
                total_chars += len(content)
        estimated_tokens = int(total_chars * 1.5)
        return estimated_tokens, total_chars

    def _check_token_limit(self, messages: List[Dict], max_tokens: int):
        """检查 prompt 是否可能超过模型上下文上限。
        若可能超过，触发回调让用户决定是否继续；回调返回 False 或未设置回调时抛出异常。"""
        estimated_prompt_tokens, total_chars = self._estimate_tokens(messages)
        total_estimated = estimated_prompt_tokens + max_tokens
        threshold = int(self.max_context_tokens * 0.9)

        if total_estimated > threshold:
            warning_msg = (
                f"提示词可能超过模型上下文上限: "
                f"字符数={total_chars}, 预计prompt_tokens={estimated_prompt_tokens}, "
                f"max_tokens={max_tokens}, 合计预计={total_estimated}, "
                f"模型上限={self.max_context_tokens} (阈值={threshold})"
            )
            logger.warning(warning_msg)

            if self.token_limit_callback:
                should_continue = self.token_limit_callback(total_estimated, self.max_context_tokens)
                if not should_continue:
                    raise PromptExceedsLimitError(warning_msg)
                logger.info("用户选择继续处理超限请求")
            else:
                raise PromptExceedsLimitError(warning_msg)

    def chat(self, messages: List[Dict], temperature: float = 0.7, max_tokens: int = 4096) -> str:
        # 打印 prompt 字符数和内容预览（debug 级别）
        estimated_tokens, total_chars = self._estimate_tokens(messages)
        preview_parts = []
        for m in messages:
            role = m.get("role", "?")
            content = m.get("content", "")
            if isinstance(content, str):
                preview_parts.append(f"[{role}](chars={len(content)}) {content[:150]}...")
        logger.debug(
            f"LLM Request: total_chars={total_chars}, est_tokens={estimated_tokens}, "
            f"max_tokens={max_tokens}, temp={temperature} | " + " | ".join(preview_parts)
        )

        # 检查 token 上限
        self._check_token_limit(messages, max_tokens)

        # 显式重试：仅对临时性错误重试，非临时性错误（认证/参数错误）立即失败
        last_exception = None
        for attempt in range(3):
            try:
                if self._client:
                    return self._chat_with_sdk(messages, temperature, max_tokens)
                else:
                    return self._chat_with_requests(messages, temperature, max_tokens)
            except Exception as e:
                last_exception = e
                if not _is_retryable_exception(e):
                    # 非临时性错误，立即抛出不重试
                    logger.error(f"LLM 调用失败(不可重试): {e}")
                    raise
                if attempt < 2:
                    wait_time = min(4 * (2 ** attempt), 10)
                    logger.warning(f"LLM 调用失败(可重试), {wait_time}秒后重试 ({attempt + 1}/3): {e}")
                    time.sleep(wait_time)

        logger.error(f"LLM 调用失败，已重试3次: {last_exception}")
        raise last_exception

    def _chat_with_sdk(self, messages: List[Dict], temperature: float, max_tokens: int) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False
        )
        choice = response.choices[0]
        content = choice.message.content
        # 记录 finish_reason 便于诊断：length=被截断, content_filter=内容过滤, stop=正常结束
        finish_reason = getattr(choice, "finish_reason", None)
        if not content:
            logger.warning(f"LLM 返回空响应: finish_reason={finish_reason}, max_tokens={max_tokens}")
        elif finish_reason == "length":
            logger.warning(f"LLM 响应疑似被 max_tokens 截断: finish_reason=length, 响应长度={len(content)}, max_tokens={max_tokens}")
        else:
            logger.debug(f"LLM 调用成功，响应长度: {len(content)}, finish_reason={finish_reason}")
        # content 可能为 None（某些过滤场景），统一为空字符串
        return content if content else ""

    def _chat_with_requests(self, messages: List[Dict], temperature: float, max_tokens: int) -> str:
        import requests
        url = f"{self.api_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        response = requests.post(url, json=payload, headers=headers, timeout=120)
        response.raise_for_status()
        result = response.json()
        choice = result["choices"][0]
        content = choice.get("message", {}).get("content", "")
        finish_reason = choice.get("finish_reason")
        if not content:
            logger.warning(f"LLM(HTTP) 返回空响应: finish_reason={finish_reason}, max_tokens={max_tokens}")
        elif finish_reason == "length":
            logger.warning(f"LLM(HTTP) 响应疑似被截断: finish_reason=length, 响应长度={len(content)}, max_tokens={max_tokens}")
        else:
            logger.debug(f"LLM HTTP 调用成功，响应长度: {len(content)}, finish_reason={finish_reason}")
        return content if content else ""

    # ========== 核心分析方法 ==========

    def analyze_segment(
        self,
        segment_content: str,
        segment_index: int,
        chapter_title: str,
        book_title: str,
        total_segments: int
    ) -> str:
        system_prompt = """你是一位专业的书籍深度解读分析师。请对书籍的一个片段进行深入分析。

严格要求：
1. 必须引用原文中的关键句段（使用「」或""标注），每段分析至少引用2-3处原文
2. 提炼该片段的核心主题和关键论点
3. 识别重要的事实、数据和论据
4. 标注原文中的主旨句、主题词、关键词
5. 分析该片段的写作风格和修辞手法
6. 评估该片段在章节中的作用和意义
7. 输出300-500字的分析内容，引用原文比例不低于30%"""

        content_for_prompt = segment_content[:3000] if len(segment_content) > 3000 else segment_content

        user_prompt = f"""请对以下书籍片段进行深度分析：

【书籍名称】：{book_title}
【章节】：{chapter_title}
【片段序号】：第 {segment_index}/{total_segments} 段

【片段原文】：
{content_for_prompt}

请生成该片段的深度分析报告，必须引用原文关键句段，聚焦核心观点和主旨。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        return self.chat(messages, temperature=0.7, max_tokens=2048)

    def fuse_segments_into_chapter(
        self,
        segment_reports: List[str],
        chapter_title: str,
        book_title: str,
        chapter_index: int,
        total_chapters: int
    ) -> str:
        system_prompt = """你是一位专业的书籍分析专家。请将同一章节的多个片段分析聚合成完整的章节解读。

严格要求：
1. 必须引用原文中的重点内容和关键句段（使用「」或""标注）
2. 梳理章节的完整逻辑脉络和叙事结构
3. 整合各片段的核心观点，形成连贯的整体分析
4. 提炼章节的中心思想和主要论点
5. 标注本章的主旨句、主题词、关键词
6. 分析章节的写作手法和论证方式
7. 评估章节在全书中的地位和作用
8. 输出800-1500字的章节综合解读
9. 不要使用任何Markdown标题符号（如#），直接以正文形式输出"""

        segments_text = "\n\n---\n\n".join([
            f"【片段 {i+1}】\n{report}"
            for i, report in enumerate(segment_reports)
        ])

        user_prompt = f"""请将以下片段分析聚合成完整的章节解读：

【书籍名称】：{book_title}
【章节】：{chapter_title}（第 {chapter_index}/{total_chapters} 章）

【片段分析合集】：
{segments_text}

请整合以上片段分析，生成该章节的完整深度解读报告。务必引用原文重点句段。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        return self.chat(messages, temperature=0.6, max_tokens=4096)

    def fuse_chapters_into_group(
        self,
        chapter_reports: List[Dict],
        group_index: int,
        book_title: str
    ) -> str:
        system_prompt = """你是一位专业的书籍分析专家。请将多个章节的解读报告聚合为分组综述。

严格要求：
1. 识别章节之间的关联、递进和呼应关系
2. 提炼共同主题和核心论点的演进脉络
3. 展示章节间的逻辑联系和思想发展
4. 引用各章节中的原文关键句段（使用「」或""标注）
5. 形成连贯的分组整体分析
6. 保持与各章节报告的一致性
7. 输出800-1200字的分组综述
8. 不要使用任何Markdown标题符号（如#），直接以正文形式输出"""

        chapters_text = "\n\n---\n\n".join([
            f"=== 章节 {cr['chapter_id']}: {cr['chapter_title']} ===\n{cr['report']}"
            for cr in chapter_reports
        ])

        user_prompt = f"""请将以下 {len(chapter_reports)} 个章节的解读报告聚合成分组综述：

【书籍名称】：{book_title}
【分组序号】：第 {group_index} 组

{chapters_text}

请生成这个分组的聚合综述，体现章节间的逻辑关联和主题演进。务必引用原文关键句段。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        return self.chat(messages, temperature=0.6, max_tokens=4096)

    # ========== 评论检索 ==========

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict]:
        """从 LLM 输出中提取并解析 JSON，支持多种容错修复。
        返回解析后的 dict，失败时返回 None。"""
        # 1. 去除 Markdown 代码围栏
        cleaned = text.strip()
        fence_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        # 2. 提取最外层的 JSON 对象（贪婪匹配第一个 { 到最后一个 }）
        json_match = re.search(r'\{[\s\S]*\}', cleaned)
        if not json_match:
            return None

        raw_json = json_match.group()

        # 3. 直接解析
        try:
            return json.loads(raw_json)
        except json.JSONDecodeError:
            pass

        # 4. 容错修复：移除尾随逗号（}, ] 前的逗号）
        repaired = re.sub(r',\s*([}\]])', r'\1', raw_json)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

        # 5. 容错修复：将中文引号替换为英文引号（LLM 常见问题）
        repaired = raw_json
        repaired = repaired.replace('\u201c', '"').replace('\u201d', '"')  # ""
        repaired = repaired.replace('\u2018', "'").replace('\u2019', "'")  # ''
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

        # 6. 容错修复：strict=False 允许字符串内含控制字符（如未转义换行）
        try:
            return json.loads(repaired, strict=False)
        except json.JSONDecodeError:
            pass

        # 7. 容错修复：strict=False + 移除尾随逗号
        repaired2 = re.sub(r',\s*([}\]])', r'\1', repaired)
        try:
            return json.loads(repaired2, strict=False)
        except json.JSONDecodeError:
            pass

        # 8. 容错修复：截断 JSON 自动补全（LLM 因 max_tokens 限制被中途截断时）
        truncated_repaired = LLMManager._repair_truncated_json(raw_json)
        if truncated_repaired != raw_json:
            try:
                return json.loads(truncated_repaired, strict=False)
            except json.JSONDecodeError:
                # 再尝试移除尾随逗号
                truncated_repaired2 = re.sub(r',\s*([}\]])', r'\1', truncated_repaired)
                try:
                    return json.loads(truncated_repaired2, strict=False)
                except json.JSONDecodeError:
                    pass

        logger.warning(f"JSON 解析失败，所有容错修复均无效，原始文本前500字符: {raw_json[:500]}")
        return None

    @staticmethod
    def _repair_truncated_json(text: str) -> str:
        """修复被截断的 JSON：丢弃未完成的值，补全未闭合的括号。
        适用于 LLM 输出因 max_tokens 限制被中途截断的场景。
        策略：扫描跟踪字符串状态与括号栈，截断到最后一个安全位置（逗号/闭合括号后），
        再逆序补全未闭合的 {/[ 。"""
        if not text:
            return text

        stack = []          # 未闭合的 { 和 [
        in_string = False
        escape = False
        last_safe_pos = 0   # 最后一个可安全截断的位置（逗号或闭合括号之后）

        for i, ch in enumerate(text):
            if escape:
                escape = False
                continue
            if ch == '\\':
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch in '{[':
                stack.append(ch)
                last_safe_pos = i + 1
            elif ch in '}]':
                if stack:
                    stack.pop()
                last_safe_pos = i + 1
            elif ch == ',':
                last_safe_pos = i + 1

        # 没有未闭合括号且不在字符串中，无需修复
        if not stack and not in_string:
            return text

        # 截断到最后安全位置，丢弃未完成的值/字符串
        repaired = text[:last_safe_pos].rstrip()
        if repaired.endswith(','):
            repaired = repaired[:-1]

        # 逆序补全未闭合的括号
        closers = {'{': '}', '[': ']'}
        for opener in reversed(stack):
            repaired += closers[opener]

        return repaired

    def search_book_reviews(self, book_title: str, book_author: str = "") -> Dict:
        """检索书籍的外部评论、名家评价和作者背景"""
        logger.info(f"开始检索《{book_title}》的外部评论和作者信息...")

        system_prompt = """你是一位图书评论研究员。请根据提供的书籍信息，生成用于网络搜索的精准关键词，并模拟搜索结果的摘要。

要求：
1. 生成3组搜索关键词组合（中文+英文）
2. 每组关键词应聚焦不同角度：名家评论、媒体评论、学术评论
3. 基于你的知识，提供该书的重要评论摘要（如果知道的话）
4. 提供作者的生平简介、文学成就和创作背景
5. 如果不确定具体评论，请提供搜索建议和可能找到评论的来源类型

以JSON格式输出：
{
  "author_bio": {
    "name": "作者名",
    "lifespan": "生卒年",
    "nationality": "国籍",
    "background": "创作背景和生平简介（100-200字）",
    "literary_achievements": "文学成就和主要作品",
    "writing_style": "写作风格特点"
  },
  "search_queries": [
    {"angle": "名家评论", "keywords_zh": "...", "keywords_en": "..."},
    {"angle": "媒体评论", "keywords_zh": "...", "keywords_en": "..."},
    {"angle": "学术评论", "keywords_zh": "...", "keywords_en": "..."}
  ],
  "known_reviews": [
    {"source": "...", "reviewer": "...", "summary": "...", "relevance": "high/medium/low"}
  ],
  "search_tips": "..."
}

重要：输出必须是合法的JSON。字符串值中不要包含未转义的双引号，如需引用请使用单引号或书名号。不要在JSON外添加任何说明文字。"""

        author_info = f"，作者：{book_author}" if book_author else ""
        user_prompt = f"""请为《{book_title}》{author_info}生成书评检索方案和作者简介。

该书的类型是文学/哲学/小说（请根据书名判断）。请生成可以在搜索引擎中使用的关键词组合，
并提供你所知道的关于这本书的重要评论、名家评价、媒体书评等信息，以及作者的生平简介。

请直接输出JSON，不要使用Markdown代码块，不要在JSON前后添加任何说明。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        try:
            result_str = self.chat(messages, temperature=0.3, max_tokens=2048)

            result = self._extract_json(result_str)
            if result is None:
                logger.warning("无法从LLM输出中解析JSON，使用原始文本作为搜索建议")
                result = {"search_queries": [], "known_reviews": [], "search_tips": result_str, "author_bio": {}}

            known_reviews = result.get("known_reviews", [])
            author_bio = result.get("author_bio", {})
            logger.info(f"检索完成: 找到 {len(known_reviews)} 条评论，作者简介: {author_bio.get('name', '未知')}")
            return result

        except Exception as e:
            logger.error(f"评论检索失败: {e}")
            return {"search_queries": [], "known_reviews": [], "search_tips": str(e), "author_bio": {}}

    # ========== 报告生成 ==========

    def generate_full_report_in_sections(
        self,
        group_summaries: List[str],
        book_title: str,
        book_author: str,
        total_chapters: int,
        review_data: Optional[Dict] = None,
        progress_callback: Optional[Callable[[float, str, str], None]] = None
    ) -> Dict:
        sections_config = [
            {"name": "preface", "title": "前言", "target_chars": 600, "prompt": "介绍书籍背景、作者意图和全书概览"},
            {"name": "chapter_analysis", "title": "全书篇章分层拆解", "target_chars": 5000, "prompt": "按分组展示，包含所有章节的脉络分析、主旨句、主题词和原文引用"},
            {"name": "concept_system", "title": "全书核心概念体系解析", "target_chars": 2500, "prompt": "提炼核心概念、理论框架"},
            {"name": "logic_critique", "title": "全书论证逻辑批判分析", "target_chars": 1500, "prompt": "评估论证的有效性和局限性"},
            {"name": "conflict_analysis", "title": "全书观点冲突对比", "target_chars": 1000, "prompt": "分析不同观点的对立与统一"},
            {"name": "conclusion", "title": "结语", "target_chars": 400, "prompt": "总结全书价值、展望和启示"}
        ]

        all_summaries_text = "\n\n".join([
            f"=== 分组 {i+1} ===\n{summary}"
            for i, summary in enumerate(group_summaries)
        ])

        reviews_text = ""
        if review_data and review_data.get("known_reviews"):
            reviews_text = "\n\n【外部评论参考】\n"
            for r in review_data["known_reviews"]:
                reviews_text += f"- [{r.get('source', '未知来源')}] {r.get('reviewer', '匿名')}: {r.get('summary', '')}\n"

        author_bio = review_data.get("author_bio", {}) if review_data else None

        generated_sections = {}

        for i, section in enumerate(sections_config):
            logger.info(f"生成报告章节: {section['title']} ({i+1}/{len(sections_config)})")

            section_content = self._generate_single_section(
                section=section,
                all_summaries_text=all_summaries_text,
                book_title=book_title,
                book_author=book_author,
                total_chapters=total_chapters,
                generated_sections=generated_sections,
                reviews_text=reviews_text,
                author_bio=author_bio
            )

            section_content = self._strip_llm_headings(section_content, section["title"])

            generated_sections[section["name"]] = {
                "title": section["title"],
                "content": section_content,
                "char_count": len(section_content)
            }

            if progress_callback:
                progress_callback(
                    (i + 1) / len(sections_config),
                    section["title"],
                    f"正在生成: {section['title']} ({i+1}/{len(sections_config)})"
                )

        full_report = self._assemble_full_report(generated_sections, book_title, book_author, review_data)

        return {
            "book_title": book_title,
            "book_author": book_author,
            "total_chapters": total_chapters,
            "report_content": full_report,
            "report_chars": len(full_report),
            "structure": generated_sections,
            "analysis_mode": "standard"
        }

    # ========== 自主解读模式 ==========

    def generate_report_structure(
        self,
        group_summaries: List[str],
        book_title: str,
        book_author: str,
        total_chapters: int,
        review_data: Optional[Dict] = None
    ) -> Dict:
        """自主解读模式 Step 1：让 LLM 基于分组综述自主提出解读结构。
        返回自定义结构 JSON（report_structure 列表 + rationale）。"""
        logger.info(f"自主解读：开始生成《{book_title}》的解读结构...")

        all_summaries_text = "\n\n".join([
            f"=== 分组 {i+1} ===\n{summary}"
            for i, summary in enumerate(group_summaries)
        ])

        reviews_text = ""
        if review_data and review_data.get("known_reviews"):
            reviews_text = "\n\n【外部评论参考】\n"
            for r in review_data["known_reviews"]:
                reviews_text += f"- [{r.get('source', '未知来源')}] {r.get('reviewer', '匿名')}: {r.get('summary', '')}\n"

        author_bio_text = ""
        if review_data and review_data.get("author_bio"):
            ab = review_data["author_bio"]
            author_bio_text = f"\n【作者背景】：{ab.get('name', book_author)}，{ab.get('background', '未知')}，写作风格：{ab.get('writing_style', '未知')}"

        system_prompt = """你是一位顶级的书籍解读策划师。请根据提供的书籍分组综述，为这本书设计一套最具洞察力、最贴合书籍内容和文体的深度解读结构。

参考（不要照搬）：标准解读结构通常是「前言、篇章分层拆解、核心概念体系、论证逻辑批判、观点冲突对比、结语」6 个章节。

设计要求：
1. 不要照搬标准解读模板！必须基于书籍本身的特点、文体、核心价值，提出具有独创性的解读角度
2. 设计 3-8 个章节，总字数控制在 8000-12000 字
3. 每个章节必须明确：
   - title: 章节标题（贴合本书内容，不要用泛泛的"概念体系"等通用名）
   - angle: 分析角度（为什么要从这个角度切入？这个角度能揭示什么？）
   - target_chars: 目标字数（500-4000 之间）
   - needs_quotation: 是否需要重点引述原文（true/false）
4. 章节之间要有清晰的逻辑递进关系（如：从背景到核心、从现象到本质、从历史到当下）
5. 副标题应体现你的解读视角（如"从权力博弈视角解读《大棋局》"）

以JSON格式输出（不要使用Markdown代码块，不要添加任何说明文字）：
{
  "report_subtitle": "副标题（体现你的解读视角）",
  "rationale": "选择此结构和角度的理由（200字内）",
  "report_structure": [
    {
      "id": "section_1",
      "title": "章节标题",
      "angle": "分析角度说明",
      "target_chars": 1500,
      "needs_quotation": true,
      "section_order": 1
    }
  ],
  "total_estimated_chars": 10000
}

重要：输出必须是合法的JSON。字符串值中不要包含未转义的双引号，如需引用请使用单引号或书名号。"""

        user_prompt = f"""请为《{book_title}》设计自主解读结构。

【书籍名称】：{book_title}
【作者】：{book_author}
【总章节数】：{total_chapters}
{author_bio_text}

【分组综述（供参考）】：
{all_summaries_text[:10000]}
{reviews_text}

请基于以上内容，设计一套贴合本书特色的深度解读结构。直接输出JSON。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        try:
            # 中文 JSON 结构每字约消耗 2 tokens，2048 易被截断导致解析失败，提升至 4096
            result_str = self.chat(messages, temperature=0.8, max_tokens=4096)

            structure = self._extract_json(result_str)
            # 判定是否需要重试：解析失败，或挽救出的章节数过少（<3，疑似被截断）
            sec_count = len(structure.get("report_structure", [])) if structure else 0
            if structure is None or sec_count < 3:
                logger.warning(
                    f"自主解读结构解析不理想(章节数={sec_count})，尝试用更紧凑的要求重试一次..."
                )
                # 重试：要求 LLM 输出更紧凑的 JSON（缩短 angle 字段），降低截断概率
                compact_messages = [
                    {"role": "system", "content": system_prompt + "\n\n额外要求：请尽量精简，每个字段的 angle 控制在 50 字以内，确保 JSON 完整可解析。"},
                    {"role": "user", "content": user_prompt}
                ]
                try:
                    retry_str = self.chat(compact_messages, temperature=0.7, max_tokens=4096)
                    retry_structure = self._extract_json(retry_str)
                    retry_sec_count = len(retry_structure.get("report_structure", [])) if retry_structure else 0
                    # 仅当重试结果更优时才采用
                    if retry_sec_count > sec_count:
                        structure = retry_structure
                        logger.info(f"紧凑重试改善结构: {sec_count} → {retry_sec_count} 章节")
                except Exception as retry_err:
                    logger.warning(f"自主解读结构紧凑重试失败: {retry_err}")

            if structure is None or not structure.get("report_structure"):
                logger.warning("自主解读结构解析仍失败，回退到标准结构")
                return self._fallback_standard_structure()

            # 校验并规范化结构
            normalized = self._normalize_custom_structure(structure)
            logger.info(
                f"自主解读结构生成完成: 副标题={normalized.get('report_subtitle', '无')}, "
                f"章节数={len(normalized['report_structure'])}, "
                f"预计总字数={normalized.get('total_estimated_chars', 0)}"
            )
            return normalized

        except Exception as e:
            logger.error(f"自主解读结构生成失败: {e}")
            return self._fallback_standard_structure()

    @staticmethod
    def _fallback_standard_structure() -> Dict:
        """自主解读失败时的回退结构（转为标准6章节）。"""
        return {
            "report_subtitle": "深度解读",
            "rationale": "自主结构生成失败，回退到标准解读结构",
            "report_structure": [
                {"id": "section_1", "title": "前言", "angle": "介绍书籍背景、作者意图和全书概览", "target_chars": 600, "needs_quotation": True, "section_order": 1},
                {"id": "section_2", "title": "全书篇章分层拆解", "angle": "按分组展示，包含所有章节的脉络分析、主旨句、主题词和原文引用", "target_chars": 5000, "needs_quotation": True, "section_order": 2},
                {"id": "section_3", "title": "全书核心概念体系解析", "angle": "提炼核心概念、理论框架", "target_chars": 2500, "needs_quotation": True, "section_order": 3},
                {"id": "section_4", "title": "全书论证逻辑批判分析", "angle": "评估论证的有效性和局限性", "target_chars": 1500, "needs_quotation": True, "section_order": 4},
                {"id": "section_5", "title": "全书观点冲突对比", "angle": "分析不同观点的对立与统一", "target_chars": 1000, "needs_quotation": True, "section_order": 5},
                {"id": "section_6", "title": "结语", "angle": "总结全书价值、展望和启示", "target_chars": 400, "needs_quotation": True, "section_order": 6}
            ],
            "total_estimated_chars": 11000
        }

    @staticmethod
    def _normalize_custom_structure(structure: Dict) -> Dict:
        """规范化自定义结构，确保字段完整且合法。"""
        sections = structure.get("report_structure", [])
        normalized_sections = []
        for i, sec in enumerate(sections):
            if not isinstance(sec, dict):
                continue
            target = sec.get("target_chars", 1500)
            try:
                target = int(target)
            except (TypeError, ValueError):
                target = 1500
            target = max(300, min(target, 5000))
            normalized_sections.append({
                "id": sec.get("id", f"section_{i+1}"),
                "title": str(sec.get("title", f"第{i+1}部分")).strip(),
                "angle": str(sec.get("angle", "")).strip(),
                "target_chars": target,
                "needs_quotation": bool(sec.get("needs_quotation", True)),
                "section_order": i + 1
            })

        if not normalized_sections:
            return LLMManager._fallback_standard_structure()

        total = sum(s["target_chars"] for s in normalized_sections)
        return {
            "report_subtitle": str(structure.get("report_subtitle", "深度解读")).strip(),
            "rationale": str(structure.get("rationale", "")).strip(),
            "report_structure": normalized_sections,
            "total_estimated_chars": total
        }

    def generate_auto_report_in_sections(
        self,
        group_summaries: List[str],
        book_title: str,
        book_author: str,
        total_chapters: int,
        custom_structure: Dict,
        review_data: Optional[Dict] = None,
        progress_callback: Optional[Callable[[float, str, str], None]] = None
    ) -> Dict:
        """自主解读模式 Step 2-3：按自定义结构逐章节生成，并组装完整报告。"""
        sections_config = custom_structure.get("report_structure", [])
        report_subtitle = custom_structure.get("report_subtitle", "深度解读")
        rationale = custom_structure.get("rationale", "")

        all_summaries_text = "\n\n".join([
            f"=== 分组 {i+1} ===\n{summary}"
            for i, summary in enumerate(group_summaries)
        ])

        reviews_text = ""
        if review_data and review_data.get("known_reviews"):
            reviews_text = "\n\n【外部评论参考】\n"
            for r in review_data["known_reviews"]:
                reviews_text += f"- [{r.get('source', '未知来源')}] {r.get('reviewer', '匿名')}: {r.get('summary', '')}\n"

        author_bio = review_data.get("author_bio", {}) if review_data else None

        generated_sections = {}

        for i, section in enumerate(sections_config):
            logger.info(f"自主解读：生成章节 {i+1}/{len(sections_config)}: {section['title']}")

            section_content = self._generate_auto_single_section(
                section=section,
                all_summaries_text=all_summaries_text,
                book_title=book_title,
                book_author=book_author,
                total_chapters=total_chapters,
                generated_sections=generated_sections,
                reviews_text=reviews_text,
                author_bio=author_bio,
                report_subtitle=report_subtitle
            )

            section_content = self._strip_llm_headings(section_content, section["title"])

            generated_sections[section["id"]] = {
                "title": section["title"],
                "angle": section.get("angle", ""),
                "content": section_content,
                "char_count": len(section_content),
                "section_order": section.get("section_order", i + 1)
            }

            if progress_callback:
                progress_callback(
                    (i + 1) / len(sections_config),
                    section["title"],
                    f"自主解读·正在生成: {section['title']} ({i+1}/{len(sections_config)})"
                )

        full_report = self._assemble_auto_full_report(
            generated_sections, book_title, book_author, report_subtitle, rationale, review_data
        )

        return {
            "book_title": book_title,
            "book_author": book_author,
            "total_chapters": total_chapters,
            "report_content": full_report,
            "report_chars": len(full_report),
            "structure": generated_sections,
            "custom_structure": custom_structure,
            "analysis_mode": "auto"
        }

    def _generate_auto_single_section(
        self,
        section: Dict,
        all_summaries_text: str,
        book_title: str,
        book_author: str,
        total_chapters: int,
        generated_sections: Dict,
        reviews_text: str = "",
        author_bio: Optional[Dict] = None,
        report_subtitle: str = ""
    ) -> str:
        """自主解读：按自定义结构生成单个章节。"""
        needs_quotation_hint = ""
        if section.get("needs_quotation", True):
            needs_quotation_hint = "- 必须引用原文重点内容，使用「」或\"\"标注原文引述\n- 标注本章涉及的主旨句、主题词、关键词"

        system_prompt = f"""你是一位顶级的书籍深度分析师。本次解读的总体视角是「{report_subtitle}」。
请撰写报告中「{section['title']}」这一部分。

本部分的分析角度：{section.get('angle', '由你根据章节标题自行决定')}

严格要求：
- 字数目标：约{section['target_chars']}字
{needs_quotation_hint}
- 可以参考外部评论观点，但需明确标注
- 保持学术性和可读性的平衡
- 禁止使用任何Markdown标题符号（#、##、###等），所有内容以正文段落形式输出
- 禁止在段落开头添加编号或标题行
- 直接开始撰写正文，不要添加任何标题"""

        previous_sections = ""
        for sid, data in generated_sections.items():
            previous_sections += f"\n\n【{data['title']}（已完成）】\n{data['content'][:500]}..."

        author_bio_text = ""
        if author_bio and section.get("section_order", 1) == 1:
            author_bio_text = f"""
【作者简介】：
- 姓名：{author_bio.get('name', book_author)}
- 生卒：{author_bio.get('lifespan', '未知')}
- 国籍：{author_bio.get('nationality', '未知')}
- 生平：{author_bio.get('background', '未知')}
- 文学成就：{author_bio.get('literary_achievements', '未知')}
- 写作风格：{author_bio.get('writing_style', '未知')}

请在首章中适当融入作者背景（100-200字），帮助读者理解作品的创作语境。"""

        user_prompt = f"""请撰写《{book_title}》深度解读报告的「{section['title']}」部分。

【书籍名称】：{book_title}
【作者】：{book_author}
【总章节数】：{total_chapters}
【解读视角】：{report_subtitle}
{author_bio_text}

【分组综述（供参考）】：
{all_summaries_text[:12000]}
{reviews_text}
{previous_sections}

请撰写「{section['title']}」部分，字数约{section['target_chars']}字。分析角度：{section.get('angle', '')}。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        logger.debug(f"自主解读 LLM Prompt [{section['title']}]: user={user_prompt[:300]}...")

        # 中文 token 估算：每字约 2.5 tokens
        max_tokens = min(
            int(section['target_chars'] * 2.5),
            int(self.max_context_tokens * 0.5)
        )
        max_tokens = max(max_tokens, int(section['target_chars'] * 1.8))

        content = self.chat(messages, temperature=0.7, max_tokens=max_tokens)

        # 空响应或极短响应：属于生成失败（非截断），用完整上下文重试一次
        if len(content) < 50:
            logger.warning(
                f"自主解读[{section['title']}] 响应过短(长度={len(content)}, 目标={section['target_chars']})，"
                f"用完整上下文重试一次..."
            )
            try:
                content = self.chat(messages, temperature=0.75, max_tokens=max_tokens)
            except Exception as retry_err:
                logger.warning(f"自主解读[{section['title']}] 重试失败: {retry_err}")

        # 截断检测与补充：仅当已有实质内容（>50字）且明显不足目标时，才做"续写补充"
        if self._is_truncated(content) and 50 < len(content) < section['target_chars'] * 0.8:
            logger.warning(
                f"自主解读[{section['title']}] 响应疑似被截断(长度={len(content)}, 目标={section['target_chars']})，尝试补充..."
            )
            content = self._complete_truncated_response(content, messages, section, max_tokens)

        return content

    def _assemble_auto_full_report(
        self,
        generated_sections: Dict,
        book_title: str,
        book_author: str,
        report_subtitle: str,
        rationale: str,
        review_data: Optional[Dict] = None
    ) -> str:
        """自主解读：组装完整报告（标题含副标题，章节按 section_order 排序）。"""
        report_parts = [
            f"# 《{book_title}》深度解读报告",
            f"\n**副标题**: {report_subtitle}",
            f"**作者**: {book_author}",
            f"**分析方法**: AI智能深度解读（自主解读模式）",
            f"**生成时间**: 2026年",
            f"**结构说明**: {rationale}",
            "\n---\n"
        ]

        # 按 section_order 排序
        sorted_sections = sorted(
            generated_sections.values(),
            key=lambda x: x.get("section_order", 0)
        )

        for data in sorted_sections:
            report_parts.append(f"\n## {data['title']}\n")
            if data.get("angle"):
                report_parts.append(f"*分析角度：{data['angle']}*\n")
            report_parts.append(data["content"])
            report_parts.append("\n")

        if review_data and review_data.get("known_reviews"):
            report_parts.append("\n---\n")
            report_parts.append("## 名家评论与外部评价\n\n")
            for r in review_data["known_reviews"]:
                source = r.get("source", "未知来源")
                reviewer = r.get("reviewer", "匿名")
                summary = r.get("summary", "")
                report_parts.append(f"- **[{source}]** {reviewer}: {summary}\n")

        report_parts.append("\n---\n")
        report_parts.append("## 溯源附录\n")
        report_parts.append("本报告由 DeepDigest AI 系统基于本地电子书内容自动生成（自主解读模式），所有分析观点均源自原书文本。\n")

        return "\n".join(report_parts)

    def _strip_llm_headings(self, content: str, section_title: str) -> str:
        """移除LLM生成内容中的Markdown标题和重复标题行"""
        lines = content.split("\n")
        cleaned_lines = []

        for line in lines:
            stripped = line.strip()

            if re.match(r'^#{1,3}\s+', stripped):
                continue

            heading_text = stripped
            for prefix in ['《', '【', '[']:
                idx = heading_text.find(prefix)
                if idx > 0:
                    heading_text = heading_text[:idx].strip()

            if heading_text and len(heading_text) < 30:
                if any(kw in heading_text for kw in ['拆解', '分析', '解析', '批判', '对比', '前言', '结语', '结论', '序言']):
                    continue

            cleaned_lines.append(line)

        result = "\n".join(cleaned_lines)
        result = re.sub(r'\n{3,}', '\n\n', result)
        return result.strip()

    def _generate_single_section(
        self,
        section: Dict,
        all_summaries_text: str,
        book_title: str,
        book_author: str,
        total_chapters: int,
        generated_sections: Dict,
        reviews_text: str = "",
        author_bio: Optional[Dict] = None
    ) -> str:
        system_prompt = f"""你是一位顶级的书籍深度分析师。请撰写报告的"{section['title']}"部分。

严格要求：
- 字数目标：约{section['target_chars']}字
- 内容要求：{section['prompt']}
- 必须引用原文重点内容，使用「」或""标注原文引述
- 标注本章涉及的主旨句、主题词、关键词
- 可以参考外部评论观点，但需明确标注
- 保持学术性和可读性的平衡
- 禁止使用任何Markdown标题符号（#、##、###等），所有内容以正文段落形式输出
- 禁止在段落开头添加编号或标题行
- 直接开始撰写正文，不要添加任何标题"""

        previous_sections = ""
        for name, data in generated_sections.items():
            previous_sections += f"\n\n【{data['title']}（已完成）】\n{data['content'][:500]}..."

        author_bio_text = ""
        if author_bio and section['name'] == 'preface':
            author_bio_text = f"""
【作者简介】：
- 姓名：{author_bio.get('name', book_author)}
- 生卒：{author_bio.get('lifespan', '未知')}
- 国籍：{author_bio.get('nationality', '未知')}
- 生平：{author_bio.get('background', '未知')}
- 文学成就：{author_bio.get('literary_achievements', '未知')}
- 写作风格：{author_bio.get('writing_style', '未知')}

请在前言中简要介绍作者背景（100-200字），帮助读者理解作品的创作语境。"""

        user_prompt = f"""请撰写《{book_title}》深度解读报告的"{section['title']}"部分。

【书籍名称】：{book_title}
【作者】：{book_author}
【总章节数】：{total_chapters}
{author_bio_text}

【分组综述（供参考）】：
{all_summaries_text[:12000]}
{reviews_text}
{previous_sections}

请撰写"{section['title']}"部分，字数约{section['target_chars']}字。务必引用原文关键句段。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        logger.debug(f"LLM Prompt [{section['title']}]: system={system_prompt[:200]}..., user={user_prompt[:300]}...")

        # 中文 token 估算：每字约 2.5 tokens，加上安全余量
        # max_tokens = 目标字数 * 2.5（中文token系数），但不超过模型上限的 50%
        max_tokens = min(
            int(section['target_chars'] * 2.5),
            int(self.max_context_tokens * 0.5)
        )
        # 最低保障：不低于 target_chars * 1.8
        max_tokens = max(max_tokens, int(section['target_chars'] * 1.8))

        content = self.chat(messages, temperature=0.7, max_tokens=max_tokens)

        # 空响应或极短响应：属于生成失败（非截断），用完整上下文重试一次
        if len(content) < 50:
            logger.warning(
                f"[{section['title']}] 响应过短(长度={len(content)}, 目标={section['target_chars']})，"
                f"用完整上下文重试一次..."
            )
            try:
                content = self.chat(messages, temperature=0.75, max_tokens=max_tokens)
            except Exception as retry_err:
                logger.warning(f"[{section['title']}] 重试失败: {retry_err}")

        # 截断检测：仅当已有实质内容（>50字）且明显不足目标时，才做续写补充
        if self._is_truncated(content) and 50 < len(content) < section['target_chars'] * 0.8:
            logger.warning(f"[{section['title']}] 响应疑似被截断(长度={len(content)}, 目标={section['target_chars']})，尝试补充...")
            content = self._complete_truncated_response(
                content, messages, section, max_tokens
            )

        return content

    @staticmethod
    def _is_truncated(text: str) -> bool:
        """检查文本是否疑似被截断（以不完整句子结尾）"""
        if not text:
            return True
        text = text.rstrip()
        # 以标点符号结尾说明完整
        if text[-1] in '。！？；：.!?;:':
            return False
        # 以引号、括号等结尾
        if text[-1] in '」」""」」】））」」"':
            return False
        # 以省略号结尾
        if text[-2:] in ['……', '...', '…']:
            return False
        return True

    def _complete_truncated_response(
        self,
        partial_content: str,
        original_messages: List[Dict],
        section: Dict,
        max_tokens: int
    ) -> str:
        """截断补充：将已有内容作为上下文，请求 LLM 继续完成"""
        # 构建补充提示
        completion_prompt = f"""以下是你之前撰写的"{section['title']}"部分的内容，但被意外截断了。
请继续完成这一部分，从断点处自然衔接，确保内容完整覆盖所有要点。

已有内容：
{partial_content}

请继续完成，字数约{section['target_chars'] - len(partial_content)}字。务必保持风格一致，引用原文关键句段。"""

        completion_messages = [
            {"role": "system", "content": original_messages[0]["content"]},
            {"role": "user", "content": completion_prompt}
        ]

        remaining_chars = max(section['target_chars'] - len(partial_content), 200)
        completion_max_tokens = min(
            int(remaining_chars * 2.5),
            int(self.max_context_tokens * 0.3)
        )

        try:
            additional = self.chat(
                completion_messages,
                temperature=0.7,
                max_tokens=completion_max_tokens
            )
            return partial_content + "\n\n" + additional
        except Exception as e:
            logger.error(f"截断补充失败: {e}")
            # 尝试简单修复：用省略号结尾
            fixed = partial_content.rstrip()
            if fixed and fixed[-1] not in '。！？；':
                fixed = fixed + '……'
            return fixed

    def _assemble_full_report(
        self,
        generated_sections: Dict,
        book_title: str,
        book_author: str,
        review_data: Optional[Dict] = None
    ) -> str:
        report_parts = [
            f"# 《{book_title}》深度解读报告",
            f"\n**作者**: {book_author}",
            f"**分析方法**: AI智能深度解读",
            f"**生成时间**: 2026年",
            "\n---\n"
        ]

        section_order = ["preface", "chapter_analysis", "concept_system", "logic_critique", "conflict_analysis", "conclusion"]

        for section_name in section_order:
            if section_name in generated_sections:
                data = generated_sections[section_name]
                report_parts.append(f"\n## {data['title']}\n")
                report_parts.append(data["content"])
                report_parts.append("\n")

        if review_data and review_data.get("known_reviews"):
            report_parts.append("\n---\n")
            report_parts.append("## 名家评论与外部评价\n\n")
            for r in review_data["known_reviews"]:
                source = r.get("source", "未知来源")
                reviewer = r.get("reviewer", "匿名")
                summary = r.get("summary", "")
                report_parts.append(f"- **[{source}]** {reviewer}: {summary}\n")

        report_parts.append("\n---\n")
        report_parts.append("## 溯源附录\n")
        report_parts.append("本报告由 DeepDigest AI 系统基于本地电子书内容自动生成，所有分析观点均源自原书文本。\n")

        return "\n".join(report_parts)

    def _parse_report_structure(self, report: str) -> Dict:
        sections = {
            "preface": "",
            "chapter_analysis": "",
            "concept_system": "",
            "logic_critique": "",
            "conflict_analysis": "",
            "conclusion": ""
        }

        patterns = [
            (r'#{1,3}\s*(?:前言|序言|引言)\s*\n', 'preface'),
            (r'#{1,3}\s*(?:全书篇章|篇章拆解|章节拆解)\s*\n', 'chapter_analysis'),
            (r'#{1,3}\s*(?:核心概念|概念体系|核心理论)\s*\n', 'concept_system'),
            (r'#{1,3}\s*(?:论证逻辑|逻辑批判|论证分析)\s*\n', 'logic_critique'),
            (r'#{1,3}\s*(?:观点冲突|观点对比|冲突分析)\s*\n', 'conflict_analysis'),
            (r'#{1,3}\s*(?:结语|结论|总结)\s*\n', 'conclusion')
        ]

        for pattern, key in patterns:
            match = re.search(pattern, report, re.IGNORECASE)
            if match:
                start = match.end()
                next_section = re.search(
                    r'#{1,3}\s*(?:前言|序言|引言|全书篇章|篇章拆解|章节拆解|核心概念|概念体系|核心理论|论证逻辑|逻辑批判|论证分析|观点冲突|观点对比|冲突分析|结语|结论|总结|溯源附录|名家评论)',
                    report[start:],
                    re.IGNORECASE
                )
                if next_section:
                    end = start + next_section.start()
                    sections[key] = report[start:end].strip()
                else:
                    sections[key] = report[start:start+2000].strip()

        return sections
