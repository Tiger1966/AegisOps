# 导入 OpenAI 异步客户端，因为硅基流动的 /v1/embeddings 完全兼容 OpenAI 协议
from openai import AsyncOpenAI

# 导入项目全局配置单例 settings（自动从 .env 读取密钥与模型名）
from app.core.config import settings

# 创建全局单例异步客户端，复用底层 httpx 的 TCP/TLS 连接池，避免每次请求重复握手
# timeout=30.0 防止上游 API 抖动导致协程无限挂起
embedding_client = AsyncOpenAI(
    api_key=settings.embedding_api_key,
    base_url=settings.embedding_base_url,
    timeout=30.0,
)


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    批量将文本列表转换为浮点数向量列表。
    参数 texts: 字符串列表，例如 ["Nginx 502 排查", "Redis 内存溢出"]
    返回值: 二维浮点数列表，外层长度等于 texts 长度，内层每条向量长度为 1024
    """
    # 防御性检查：如果传入空列表，直接返回空列表，不浪费一次网络请求
    if not texts:
        return []

    # 异步调用硅基流动 /v1/embeddings 接口，批量把多条文本一次性编码为向量
    # 注意：BAAI/bge-m3 固定输出 1024 维，不要传 dimensions 参数，否则接口会报错
    response = await embedding_client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
        encoding_format="float",
    )

    # 定义结果列表，用于按原始顺序收集每条文本对应的向量
    vectors: list[list[float]] = []

    # 遍历接口返回的 data 列表，取出每个元素的 embedding 浮点数组
    for item in response.data:
        vectors.append(item.embedding)

    # 返回所有文本对应的二维向量列表
    return vectors
