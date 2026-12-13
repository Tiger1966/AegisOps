# 导入 OpenAI 异步客户端，用于以 OpenAI 兼容协议异步调用 DeepSeek 等大模型服务
from openai import AsyncOpenAI

# 导入项目全局配置单例 settings
from app.core.config import settings

# 创建全局单例异步 LLM 客户端，复用底层 HTTP 连接池，避免每次请求重复建连
# 显式设置 30 秒超时，防止上游大模型抖动导致异步协程无限挂起
llm_client = AsyncOpenAI(
    api_key=settings.llm_api_key,
    base_url=settings.llm_base_url,
    timeout=30.0,
)
