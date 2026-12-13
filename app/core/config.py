from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_api_key: str = "ollama"
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen2.5:7b"
    redis_url : str = "redis://127.0.0.1:6379/0"
    database_url: str = "mysql+aiomysql://root:aegisops_root_pass@127.0.0.1:3306/aegisops"
    jwt_secret_key: str = "dev-only-change-in-production-aegisops-2026"
    jwt_expire_minutes: int = 120
    # 固定写法：指定从根目录的 .env 文件加载配置，遇到多余未定义的配置项直接忽略
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    # Embedding 服务基础地址，默认指向硅基流动
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    # Embedding API 密钥，无默认值，启动时强制从 .env 读取，缺失直接报错
    embedding_api_key: str
    # Embedding 模型名称，默认使用 BAAI/bge-m3
    embedding_model: str = "BAAI/bge-m3"
    # Rerank 精排模型名称，默认复用硅基流动的 BAAI/bge-reranker-v2-m3
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    # Rerank 相关性得分阈值，低于该分数的无关文档将被直接过滤，防止强行召回无关资料
    rerank_score_threshold: float = 0.25
    # Qdrant 服务地址，默认指向本机 6333 端口
    qdrant_url: str = "http://127.0.0.1:6333"
    # Qdrant 向量集合名（类似数据库表名）
    qdrant_collection: str = "aegisops_docs"


# 全局单例配置对象，其他文件直接 import settings 使用
settings = Settings()
