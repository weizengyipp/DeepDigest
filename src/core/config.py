import os
from dotenv import load_dotenv
from pathlib import Path


class Config:
    def __init__(self, env_path: str = None):
        if env_path is None:
            env_path = Path(__file__).parent.parent.parent / ".env"
        
        if env_path.exists():
            load_dotenv(env_path)
        
        self._init_paths()
        self._init_llm_config()
        self._init_embedding_config()
        self._init_report_config()

    def _init_paths(self):
        self.project_root = Path(__file__).parent.parent.parent
        self.data_dir = self.project_root / "data"
        self.cache_dir = self.data_dir / "cache"
        self.logs_dir = self.project_root / "logs"

        for d in [self.data_dir, self.cache_dir, self.logs_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def _init_llm_config(self):
        self.zhipu_api_key = os.getenv("ZHIPU_API_KEY", "")
        self.zhipu_api_url = os.getenv("ZHIPU_API_URL", "https://open.bigmodel.cn/api/paas/v4")
        self.zhipu_model = os.getenv("ZHIPU_MODEL", "glm-4-air")

    def _init_embedding_config(self):
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "embedding-3")
        self.segment_max_chars = int(os.getenv("SEGMENT_MAX_CHARS", "2000"))

    def _init_report_config(self):
        self.report_target_words = int(os.getenv("REPORT_TARGET_WORDS", "10000"))
        # 解读模式：standard（标准解读，固定6大章节）| auto（自主解读，LLM自主决定结构）
        self.analysis_mode = os.getenv("ANALYSIS_MODE", "standard")
    
    def validate(self):
        warnings = []
        if not self.zhipu_api_key or self.zhipu_api_key == "your_api_key_here":
            warnings.append("ZHIPU_API_KEY 未配置或使用默认值，将无法调用AI模型")

        required_paths = [self.data_dir, self.cache_dir]
        for path in required_paths:
            if not path.exists():
                warnings.append(f"必要路径不存在: {path}")

        if self.analysis_mode not in ("standard", "auto"):
            warnings.append(f"ANALYSIS_MODE 值非法: {self.analysis_mode}（应为 standard 或 auto），将回退到 standard")

        return warnings
