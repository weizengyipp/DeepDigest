import os
import sys
import json
import tempfile
from pathlib import Path
from typing import Dict
from loguru import logger

from src.core.config import Config
from src.core.document_parser import DocumentParser
from src.core.llm_manager import LLMManager
from src.agents.deep_digest_agent import DeepDigestAgent


def setup_logging(log_dir: str):
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    logger.add(
        log_path / "deepdigest_{time:YYYY-MM-DD}.log",
        rotation="00:00",
        retention="30 days",
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {module}:{function}:{line} - {message}"
    )
    
    logger.add(
        sys.stdout,
        level="INFO",
        format="{time:HH:mm:ss} | {level} | {message}"
    )


def console_progress_callback(progress: float, stage: str, message: str):
    bar_length = 50
    filled = int(bar_length * progress)
    bar = '█' * filled + '░' * (bar_length - filled)
    sys.stdout.write(f'\r[{bar}] {progress*100:.1f}% | {stage}: {message[:60]}')
    sys.stdout.flush()


def console_token_limit_callback(estimated_tokens: int, max_tokens: int) -> bool:
    """CLI 模式的 token 超限回调：打印警告并询问用户是否继续"""
    print(f"\n⚠️  提示词预计 {estimated_tokens:,} tokens，可能超过模型上下文上限 {max_tokens:,} tokens。")
    try:
        answer = input("是否继续处理？(y/n): ").strip().lower()
        return answer in ('y', 'yes', '是')
    except (EOFError, KeyboardInterrupt):
        return False


def create_agent(config: Config, progress_callback=None) -> DeepDigestAgent:
    llm_manager = LLMManager(
        api_key=config.zhipu_api_key,
        api_url=config.zhipu_api_url,
        model=config.zhipu_model,
        embedding_model=config.embedding_model,
        token_limit_callback=console_token_limit_callback
    )
    
    agent = DeepDigestAgent(
        llm_manager=llm_manager,
        config=config,
        progress_callback=progress_callback
    )
    
    return agent


def process_book(file_path: str, config: Config, progress_callback=None, analysis_mode: str = "standard") -> Dict:
    logger.info(f"开始处理书籍: {file_path}（解读模式: {analysis_mode}）")
    
    parser = DocumentParser(cache_dir=str(config.cache_dir))
    book_info = parser.parse_file(file_path)
    
    agent = create_agent(config, progress_callback)
    
    try:
        result = agent.run(book_info, analysis_mode=analysis_mode)
        
        output_dir = Path(config.project_root) / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 按模式区分报告文件名
        mode_suffix = "auto" if analysis_mode == "auto" else "standard"
        report_file = output_dir / f"{book_info['title']}_deep_digest_{mode_suffix}.md"
        
        final_report = result.get("final_report", {})
        report_content = final_report.get("report_content", "")
        
        report_file.write_text(report_content, encoding="utf-8")
        
        logger.info(f"报告已保存: {report_file}")
        
        chain_log = result.get("chain_log", [])
        log_file = output_dir / f"{book_info['title']}_chain_log.json"
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(chain_log, f, ensure_ascii=False, indent=2)
        
        return {
            "success": True,
            "report_path": str(report_file),
            "log_path": str(log_file),
            "report_chars": len(report_content),
            "chapter_reports_count": len(result.get("chapter_reports", [])),
            "analysis_mode": analysis_mode,
            "errors": result.get("errors", [])
        }
        
    except Exception as e:
        logger.error(f"书籍处理失败: {e}")
        return {
            "success": False,
            "error": str(e)
        }


def main():
    config = Config()
    setup_logging(str(config.logs_dir))
    
    warnings = config.validate()
    if warnings:
        logger.warning("配置警告:")
        for w in warnings:
            logger.warning(f"  - {w}")
    
    # 解析命令行参数
    import argparse
    parser = argparse.ArgumentParser(description="DeepDigest - 本地电子书深度解读系统")
    parser.add_argument("file_path", nargs="?", help="电子书文件路径（不提供则启动GUI）")
    parser.add_argument("--mode", choices=["standard", "auto"], default=config.analysis_mode,
                        help="解读模式: standard(标准解读，固定6章节) | auto(自主解读，LLM自主决定结构)。默认: %(default)s")
    args = parser.parse_args()
    
    if args.file_path:
        file_path = args.file_path
        if os.path.exists(file_path):
            logger.info(f"开始命令行模式处理（解读模式: {args.mode}）...")
            result = process_book(file_path, config, console_progress_callback, analysis_mode=args.mode)
            logger.info(f"\n处理结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
        else:
            logger.error(f"文件不存在: {file_path}")
            sys.exit(1)
    else:
        logger.info("启动 GUI 模式...")
        try:
            from src.frontend.gui_app import DeepDigestGUI
            app = DeepDigestGUI()
            app.run()
        except Exception as e:
            logger.error(f"GUI 启动失败: {e}")
            logger.info("尝试使用命令行模式...")
            logger.info("使用方法: python main.py <文件路径> [--mode standard|auto]")
            sys.exit(1)


if __name__ == "__main__":
    main()
