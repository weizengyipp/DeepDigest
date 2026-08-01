import os
import sys
import json
import queue
import threading
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import Config
from src.core.document_parser import DocumentParser
from src.core.llm_manager import LLMManager
from src.agents.deep_digest_agent import DeepDigestAgent


class DeepDigestGUI:
    def __init__(self):
        self.config = Config()
        self.output_dir = self.config.project_root / "output"
        self.progress_queue = queue.Queue()
        self.is_processing = False
        self.agent_thread = None

        self._setup_window()
        self._setup_styles()
        self._build_ui()
        self._poll_queue()

    def _setup_window(self):
        self.root = tk.Tk()
        self.root.title("DeepDigest - 本地电子书深度解读系统")
        self.root.geometry("780x650")
        self.root.minsize(700, 600)

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 16, "bold"))
        style.configure("Subtitle.TLabel", font=("Microsoft YaHei UI", 10))
        style.configure("Info.TLabel", font=("Microsoft YaHei UI", 9), foreground="#666666")
        style.configure("Success.TLabel", font=("Microsoft YaHei UI", 10), foreground="#2e7d32")
        style.configure("Error.TLabel", font=("Microsoft YaHei UI", 10), foreground="#c62828")
        style.configure("Primary.TButton", font=("Microsoft YaHei UI", 11, "bold"))
        style.configure("Status.TLabel", font=("Microsoft YaHei UI", 9), foreground="#1976d2")

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=15)
        main_frame.pack(fill=tk.BOTH, expand=True)

        title_frame = ttk.Frame(main_frame)
        title_frame.pack(fill=tk.X, pady=(0, 15))
        ttk.Label(title_frame, text="📚 DeepDigest", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(title_frame, text="本地电子书深度解读系统", style="Subtitle.TLabel").pack(side=tk.LEFT, padx=(10, 0), pady=(5, 0))

        file_frame = ttk.LabelFrame(main_frame, text=" 选择文件 ", padding=10)
        file_frame.pack(fill=tk.X, pady=(0, 10))

        self.file_path_var = tk.StringVar()
        file_entry = ttk.Entry(file_frame, textvariable=self.file_path_var, font=("Microsoft YaHei UI", 10))
        file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        ttk.Button(file_frame, text="浏览...", command=self._browse_file).pack(side=tk.RIGHT)

        output_frame = ttk.LabelFrame(main_frame, text=" 输出目录 ", padding=10)
        output_frame.pack(fill=tk.X, pady=(0, 10))

        self.output_dir_var = tk.StringVar(value=str(self.output_dir))
        ttk.Label(output_frame, textvariable=self.output_dir_var, style="Info.TLabel", wraplength=700).pack(anchor=tk.W)

        self.open_output_btn = ttk.Button(output_frame, text="打开输出目录", command=self._open_output_dir)
        self.open_output_btn.pack(anchor=tk.E, pady=(5, 0))

        mode_frame = ttk.LabelFrame(main_frame, text=" 解读模式 ", padding=10)
        mode_frame.pack(fill=tk.X, pady=(0, 10))

        self.analysis_mode_var = tk.StringVar(value=self.config.analysis_mode if self.config.analysis_mode in ("standard", "auto") else "standard")

        mode_inner = ttk.Frame(mode_frame)
        mode_inner.pack(fill=tk.X)

        ttk.Radiobutton(
            mode_inner,
            text="标准解读",
            value="standard",
            variable=self.analysis_mode_var
        ).pack(side=tk.LEFT, padx=(0, 20))

        ttk.Radiobutton(
            mode_inner,
            text="自主解读",
            value="auto",
            variable=self.analysis_mode_var
        ).pack(side=tk.LEFT, padx=(0, 20))

        ttk.Label(
            mode_inner,
            text="标准解读：固定6大章节结构（前言/篇章拆解/概念体系/逻辑批判/冲突对比/结语）\n自主解读：由大模型自主决定解读角度和结构（多一次结构生成调用，角度更灵活）",
            font=("Microsoft YaHei UI", 8),
            foreground="#888888",
            wraplength=700,
            justify=tk.LEFT
        ).pack(anchor=tk.W, pady=(5, 0))

        status_frame = ttk.Frame(main_frame)
        status_frame.pack(fill=tk.X, pady=(0, 5))

        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(status_frame, text="当前状态: ", font=("Microsoft YaHei UI", 10)).pack(side=tk.LEFT)
        ttk.Label(status_frame, textvariable=self.status_var, style="Status.TLabel").pack(side=tk.LEFT)

        steps_frame = ttk.Frame(main_frame)
        steps_frame.pack(fill=tk.X, pady=(0, 10))

        self.steps_var = tk.StringVar(value="")
        ttk.Label(steps_frame, textvariable=self.steps_var, font=("Microsoft YaHei UI", 9), foreground="#666666", wraplength=740, justify=tk.LEFT).pack(anchor=tk.W)

        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X)

        self.start_btn = ttk.Button(
            btn_frame,
            text="🚀 开始深度解读",
            style="Primary.TButton",
            command=self._start_processing
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.config_status_var = tk.StringVar()
        self._update_config_status()
        ttk.Label(btn_frame, textvariable=self.config_status_var, style="Info.TLabel").pack(side=tk.RIGHT)

    def _update_config_status(self):
        api_key_configured = "✔" if self.config.zhipu_api_key else "✘"
        self.config_status_var.set(f"API Key: {api_key_configured} | 模型: {self.config.zhipu_model}")

    def _browse_file(self):
        filetypes = [
            ("所有支持的文件", "*.epub *.txt *.md *.pdf *.docx"),
            ("EPUB 文件", "*.epub"),
            ("文本文件", "*.txt *.md"),
            ("PDF 文件", "*.pdf"),
            ("Word 文件", "*.docx"),
            ("所有文件", "*.*")
        ]

        filepath = filedialog.askopenfilename(
            title="选择要解读的书籍文件",
            filetypes=filetypes
        )

        if filepath:
            self.file_path_var.set(filepath)
            self._log(f"已选择文件: {filepath}", "info")

    def _open_output_dir(self):
        output_path = str(self.output_dir)
        if sys.platform == "win32":
            os.startfile(output_path)
        elif sys.platform == "darwin":
            os.system(f'open "{output_path}"')
        else:
            os.system(f'xdg-open "{output_path}"')

    def _clear_log(self):
        pass

    def _log(self, message: str, level: str = "info"):
        pass

    def _start_processing(self):
        if self.is_processing:
            return

        file_path = self.file_path_var.get().strip()
        if not file_path:
            messagebox.showwarning("提示", "请先选择一个文件！")
            return

        if not os.path.exists(file_path):
            messagebox.showerror("错误", f"文件不存在:\n{file_path}")
            return

        if not self.config.zhipu_api_key:
            messagebox.showerror("错误", "ZHIPU_API_KEY 未配置！\n请在 .env 文件中设置 API Key。")
            return

        self.is_processing = True
        self.start_btn.config(state=tk.DISABLED)
        self.status_var.set("准备中...")
        self.steps_var.set("阶段: 1/7 准备 → 2/7 文档分段 → 3/7 片段分析 → 4/7 评论检索 → 5/7 章节融合 → 6/7 分组融合 → 7/7 最终报告生成")
        self._log("=" * 50, "info")
        self._log(f"开始处理: {file_path}", "info")

        self.agent_thread = threading.Thread(
            target=self._process_file,
            args=(file_path,),
            daemon=True
        )
        self.agent_thread.start()

    def _process_file(self, file_path: str):
        try:
            parser = DocumentParser(cache_dir=str(self.config.cache_dir))
            book_info = parser.parse_file(file_path)

            self.progress_queue.put(("log", f"📖 文件解析完成: {book_info['title']}, 共 {book_info['total_chapters']} 个有效章节", "info"))
            self.progress_queue.put(("status", "初始化处理引擎..."))
            self.progress_queue.put(("step", "阶段 1/7 完成 → 进入阶段 2/7: 文档分段"))

            llm_manager = LLMManager(
                api_key=self.config.zhipu_api_key,
                api_url=self.config.zhipu_api_url,
                model=self.config.zhipu_model,
                embedding_model=self.config.embedding_model,
                token_limit_callback=self._token_limit_callback
            )

            self._current_stage_index = 0
            self._stage_steps = {
                "准备": 1, "文档分段": 2, "片段分析": 3,
                "评论检索": 4, "章节融合": 5, "分组融合": 6, "最终报告": 7
            }

            def progress_callback(progress: float, stage: str, message: str):
                stage_num = self._stage_steps.get(stage, self._current_stage_index)
                if stage_num != self._current_stage_index:
                    self._current_stage_index = stage_num
                    remaining = 7 - stage_num
                    steps_text = f"阶段 {stage_num}/7: {stage} 进行中"
                    if remaining > 0:
                        steps_text += f"  |  剩余 {remaining} 个阶段: "
                        remaining_stages = [k for k, v in self._stage_steps.items() if v > stage_num]
                        steps_text += " → ".join(remaining_stages)
                    else:
                        steps_text += "  |  即将完成"
                    self.progress_queue.put(("step", steps_text))
                self.progress_queue.put(("status", f"{stage}: {message}"))

            agent = DeepDigestAgent(
                llm_manager=llm_manager,
                config=self.config,
                progress_callback=progress_callback
            )

            # 读取 GUI 选择的解读模式并规范化
            analysis_mode = self.analysis_mode_var.get()
            if analysis_mode not in ("standard", "auto"):
                analysis_mode = "standard"
            mode_label = "自主解读" if analysis_mode == "auto" else "标准解读"
            mode_suffix = "auto" if analysis_mode == "auto" else "standard"

            self.progress_queue.put(("log", f"🤖 Agent 初始化完成，开始深度解读流程（{mode_label}模式）...", "success"))
            self.progress_queue.put(("log", "📋 处理流程: 7个阶段依次执行", "info"))

            result = agent.run(book_info, analysis_mode=analysis_mode)

            output_dir = result.get("output_dir", str(self.output_dir))
            report_content = result.get("final_report", {}).get("report_content", "")

            # 按模式后缀定位报告文件（与 agent 内部命名一致）
            report_file = Path(output_dir) / "04_final" / f"final_report_{mode_suffix}.md"
            if not report_file.exists():
                # 兼容旧命名
                legacy_file = Path(output_dir) / "04_final" / "final_report.md"
                if legacy_file.exists():
                    report_file = legacy_file
                else:
                    report_file = self.output_dir / f"{book_info['title']}_deep_digest_{mode_suffix}.md"
                    report_file.write_text(report_content, encoding="utf-8")

            self.progress_queue.put(("status", "✅ 完成！"))
            self.progress_queue.put(("step", "全部 7/7 阶段已完成"))

            if result.get("success"):
                self.progress_queue.put(("log", "🎉 解读完成！", "success"))
                self.progress_queue.put(("log", f"📊 报告字数: {len(report_content)}", "info"))
                self.progress_queue.put(("log", f"📁 输出目录: {output_dir}", "info"))
                self.progress_queue.put(("log", f"📄 完整报告: {report_file}", "success"))

                self._save_result_summary(result, output_dir)

                self.progress_queue.put(("complete", {
                    "success": True,
                    "report_path": str(report_file),
                    "output_dir": output_dir,
                    "report_chars": len(report_content),
                    "chapter_reports": len(result.get("chapter_reports", [])),
                    "errors": result.get("errors", [])
                }))
            else:
                errors = result.get("errors", [])
                self.progress_queue.put(("log", f"❌ 处理失败: {', '.join(errors)}", "error"))
                self.progress_queue.put(("complete", {
                    "success": False,
                    "errors": errors
                }))

        except Exception as e:
            self.progress_queue.put(("log", f"❌ 处理异常: {str(e)}", "error"))
            self.progress_queue.put(("complete", {
                "success": False,
                "errors": [str(e)]
            }))

    def _token_limit_callback(self, estimated_tokens: int, max_tokens: int) -> bool:
        """Token 超限回调（在工作线程中调用，通过 root.after 切换到主线程显示对话框）"""
        import threading
        event = threading.Event()
        result = [False]

        def ask_user():
            try:
                answer = messagebox.askyesno(
                    "提示词超限警告",
                    f"提示词预计 {estimated_tokens:,} tokens，"
                    f"可能超过模型上下文上限 {max_tokens:,} tokens。\n\n"
                    f"是否继续处理？\n（选择「否」将终止当前处理）"
                )
                result[0] = answer
            except Exception:
                result[0] = False
            finally:
                event.set()

        self.root.after(0, ask_user)
        event.wait(timeout=300)
        return result[0]

    def _save_result_summary(self, result: Dict, output_dir: str):
        summary_file = Path(output_dir) / "result_summary.json"
        summary = {
            "timestamp": datetime.now().isoformat(),
            "success": result.get("success", False),
            "book_title": result.get("final_report", {}).get("book_title", ""),
            "report_chars": result.get("final_report", {}).get("report_chars", 0),
            "chapter_reports_count": len(result.get("chapter_reports", [])),
            "group_summaries_count": len(result.get("group_summaries", [])),
            "analysis_mode": result.get("analysis_mode", "standard"),
            "output_dir": output_dir,
            "errors": result.get("errors", []),
        }
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    def _poll_queue(self):
        try:
            while True:
                msg = self.progress_queue.get_nowait()

                if not isinstance(msg, tuple) or len(msg) < 2:
                    continue

                msg_type = msg[0]
                msg_value = msg[1]

                if msg_type == "step":
                    self.steps_var.set(str(msg_value))
                elif msg_type == "status":
                    self.status_var.set(msg_value)
                elif msg_type == "log":
                    pass
                elif msg_type == "complete":
                    self.is_processing = False
                    self.start_btn.config(state=tk.NORMAL)
                    result_info = msg_value

                    if result_info.get("success"):
                        messagebox.showinfo(
                            "完成",
                            f"深度解读完成！\n\n"
                            f"报告字数: {result_info.get('report_chars', 0):,}\n"
                            f"章节报告数: {result_info.get('chapter_reports', 0)}\n\n"
                            f"输出目录:\n{result_info.get('output_dir', '')}"
                        )
                    else:
                        error_msg = "\n".join(result_info.get("errors", ["未知错误"]))
                        messagebox.showerror("失败", f"处理失败:\n{error_msg}")

        except queue.Empty:
            pass

        self.root.after(100, self._poll_queue)

    def run(self):
        warnings = self.config.validate()
        if warnings:
            messagebox.showwarning("配置警告", "\n".join(warnings))

        self.root.mainloop()


if __name__ == "__main__":
    app = DeepDigestGUI()
    app.run()
