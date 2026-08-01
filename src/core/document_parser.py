import os
import re
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from loguru import logger

import ebooklib
from ebooklib import epub
from markitdown import MarkItDown


class DocumentParser:
    NON_CONTENT_KEYWORDS = [
        "版权", "copyright", "版权所有", "未经授权", "翻印必究",
        "前言", "序言", "序", "导言", "引言", "preface", "preface", "foreword",
        "附录", "appendix", "appendices",
        "后记", "后记", "结语", "尾声", "epilogue", "afterword",
        "参考书目", "参考文献", "bibliography", "references",
        "索引", "index",
        "致谢", "acknowledgments", "acknowledgements",
        "封面", "扉页", "版权页",
        "作品简介", "作者简介", "内容简介", "内容提要",
        "出版说明", "编者的话",
        "经典语录", "名句",
    ]

    def __init__(self, cache_dir: str = "./data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.md_converter = MarkItDown()
        
        logger.info("DocumentParser 初始化完成")

    def _is_non_content_chapter(self, title: str, content: str) -> bool:
        """判断章节是否为非作品主体内容（版权页、前言、附录等）"""
        title_lower = title.lower()
        for keyword in self.NON_CONTENT_KEYWORDS:
            if keyword.lower() in title_lower:
                logger.debug(f"跳过非内容章节: {title} (匹配标题关键词: {keyword})")
                return True

        if len(content.strip()) < 200:
            logger.debug(f"跳过过短章节: {title} ({len(content)}字)")
            return True

        # 检查内容前500字符是否包含非内容关键词（用于标题为通用名如"Chapter 0"的情况）
        content_head = content[:500].lower()
        content_head_stripped = re.sub(r'\s+', '', content[:500])
        for keyword in self.NON_CONTENT_KEYWORDS:
            kw_lower = keyword.lower()
            if kw_lower in content_head or keyword in content_head_stripped:
                logger.debug(f"跳过非内容章节: {title} (匹配内容关键词: {keyword})")
                return True

        return False
    
    def parse_file(self, file_path: str) -> Dict:
        file_path = Path(file_path)
        ext = file_path.suffix.lower()
        
        logger.info(f"开始解析文件: {file_path.name}, 类型: {ext}")
        
        try:
            if ext == ".epub":
                result = self._parse_epub(file_path)
            elif ext in [".txt", ".md", ".markdown"]:
                result = self._parse_text(file_path)
            elif ext in [".pdf", ".docx", ".pptx", ".xlsx", ".html"]:
                result = self._parse_with_markitdown(file_path)
            else:
                raise ValueError(f"不支持的文件格式: {ext}")
            
            self._save_chapter_cache(result)
            logger.info(f"文件解析完成: {file_path.name}, 章节数: {len(result['chapters'])}")
            return result
            
        except Exception as e:
            logger.error(f"文件解析失败: {file_path.name}, 错误: {e}")
            raise
    
    def _parse_epub(self, file_path: Path) -> Dict:
        book = epub.read_epub(str(file_path))
        
        chapters = []
        chapter_id = 0
        
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            content = item.get_content().decode("utf-8", errors="ignore")
            text = self._html_to_text(content)
            
            if len(text.strip()) > 100:
                title = self._extract_title(content, f"Chapter {chapter_id}")
                if self._is_non_content_chapter(title, text):
                    continue
                chapter_id += 1
                chapters.append({
                    "id": chapter_id,
                    "title": title,
                    "content": text,
                    "word_count": len(text)
                })
        
        book_info = {
            "title": self._get_book_title(book),
            "author": self._get_book_author(book),
            "file_type": "epub",
            "file_name": file_path.name,
            "total_chapters": len(chapters),
            "chapters": chapters
        }
        
        return book_info
    
    def _parse_text(self, file_path: Path) -> Dict:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        
        chapters = self._split_by_headers(content)
        
        if not chapters:
            chapters = self._split_by_paragraphs(content)

        chapters = [ch for ch in chapters if not self._is_non_content_chapter(ch["title"], ch["content"])]
        
        book_info = {
            "title": file_path.stem,
            "author": "Unknown",
            "file_type": file_path.suffix,
            "file_name": file_path.name,
            "total_chapters": len(chapters),
            "chapters": chapters
        }
        
        return book_info
    
    def _parse_with_markitdown(self, file_path: Path) -> Dict:
        try:
            result = self.md_converter.convert(str(file_path))
            content = result.text_content
            
            chapters = self._split_by_headers(content)
            if not chapters:
                chapters = self._split_by_paragraphs(content)

            chapters = [ch for ch in chapters if not self._is_non_content_chapter(ch["title"], ch["content"])]
            
            return {
                "title": file_path.stem,
                "author": "Unknown",
                "file_type": file_path.suffix,
                "file_name": file_path.name,
                "total_chapters": len(chapters),
                "chapters": chapters
            }
        except Exception as e:
            logger.error(f"MarkItDown 解析失败: {e}")
            raise
    
    def _html_to_text(self, html_content: str) -> str:
        text = re.sub(r'<[^>]+>', ' ', html_content)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text
    
    def _extract_title(self, html_content: str, default: str) -> str:
        title_match = re.search(r'<title[^>]*>([^<]+)</title>', html_content, re.IGNORECASE)
        if title_match:
            return title_match.group(1).strip()
        
        h_match = re.search(r'<h[1-6][^>]*>([^<]+)</h[1-6]>', html_content, re.IGNORECASE)
        if h_match:
            return h_match.group(1).strip()
        
        return default
    
    def _get_book_title(self, book) -> str:
        metadata = book.get_metadata("DC", "title")
        if metadata:
            return metadata[0][0]
        return "Unknown Book"
    
    def _get_book_author(self, book) -> str:
        metadata = book.get_metadata("DC", "author")
        if metadata:
            return metadata[0][0]
        return "Unknown"
    
    def _split_by_headers(self, content: str) -> List[Dict]:
        chapters = []
        
        headers = list(re.finditer(r'^(第[一二三四五六七八九十百千零\d]+[章节回卷篇部编]|Chapter\s+\d+|CHAPTER\s+\d+|[一二三四五六七八九十]+、|\d+\.\d+)\s*(.+)$', content, re.MULTILINE))
        
        if not headers:
            return self._split_by_paragraphs(content)
        
        for i, match in enumerate(headers):
            start = match.start()
            end = headers[i + 1].start() if i + 1 < len(headers) else len(content)
            
            chapter_content = content[start:end].strip()
            if len(chapter_content) > 50:
                chapters.append({
                    "id": i + 1,
                    "title": match.group(0).strip(),
                    "content": chapter_content,
                    "word_count": len(chapter_content)
                })
        
        return chapters
    
    def _split_by_paragraphs(self, content: str) -> List[Dict]:
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
        
        chunks = []
        current_chunk = ""
        chunk_id = 0
        
        for para in paragraphs:
            if len(current_chunk) + len(para) > 3000:
                chunk_id += 1
                chunks.append({
                    "id": chunk_id,
                    "title": f"Section {chunk_id}",
                    "content": current_chunk,
                    "word_count": len(current_chunk)
                })
                current_chunk = para
            else:
                current_chunk += "\n\n" + para if current_chunk else para
        
        if current_chunk:
            chunk_id += 1
            chunks.append({
                "id": chunk_id,
                "title": f"Section {chunk_id}",
                "content": current_chunk,
                "word_count": len(current_chunk)
            })
        
        return chunks
    
    def _save_chapter_cache(self, book_info: Dict):
        cache_file = self.cache_dir / f"{book_info['file_name']}_parsed.json"
        
        cache_data = {
            "title": book_info["title"],
            "author": book_info["author"],
            "file_type": book_info["file_type"],
            "total_chapters": book_info["total_chapters"],
            "chapters": [
                {
                    "id": ch["id"],
                    "title": ch["title"],
                    "word_count": ch["word_count"]
                }
                for ch in book_info["chapters"]
            ]
        }
        
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        
        logger.debug(f"章节缓存已保存: {cache_file}")
    
    def load_cached_parse(self, file_name: str) -> Optional[Dict]:
        cache_file = self.cache_dir / f"{file_name}_parsed.json"
        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def split_chapter_into_segments(self, chapter_content: str, max_segment_chars: int = 2000) -> List[Dict]:
        paragraphs = [p.strip() for p in re.split(r'\n\n+|\n', chapter_content) if p.strip()]

        if not paragraphs:
            return []

        segments = []
        current_segment = ""
        segment_id = 0

        for para in paragraphs:
            if len(current_segment) + len(para) > max_segment_chars and current_segment:
                segment_id += 1
                segments.append({
                    "id": segment_id,
                    "content": current_segment.strip(),
                    "word_count": len(current_segment)
                })
                current_segment = para
            else:
                current_segment += "\n" + para if current_segment else para

        if current_segment:
            segment_id += 1
            segments.append({
                "id": segment_id,
                "content": current_segment.strip(),
                "word_count": len(current_segment)
            })

        return segments
