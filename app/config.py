import os
from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    """应用配置"""

    # API 配置
    app_name:str = "RAG Document Q&A API"
    app_version:str = "0.1.0"
    debug: bool = False

    # LLM 配置
    dashscope_api_key: str
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen-plus"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 2000

    # HuggingFace 配置
    hf_token: str | None = None

    # RAG 配置
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    chunk_size: int = 500
    chunk_overlap:int = 50
    retriever_k: int = 3

    # 路径配置
    documents_dir: str = "data/documents"
    vector_db_dir: str = "vector_db"

    @property
    def vector_db_path(self) -> str:
        # 向量数据库索引文件路径
        return os.path.join(self.vector_db_dir, "index.faiss")

    class Config:
        env_file = ".env"
        extra = "allow"
        case_sensitive = False

@lru_cache()
def get_settings():
    """获取配置单例"""
    return Settings()