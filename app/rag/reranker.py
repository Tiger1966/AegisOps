# 导入标准日志模块，用于记录 Rerank API 降级告警与完整异常堆栈
import logging

# 导入异步 HTTP 客户端库 httpx，复用连接池调用硅基流动 /rerank 接口
import httpx

# 导入项目全局配置（含 embedding_base_url、embedding_api_key、rerank_model、rerank_score_threshold）
from app.core.config import settings

# 导入检索阶段统一的切片数据结构定义
from app.rag.hybrid_retriever import RetrievedChunk

# 定义 Rerank 模块专属日志记录器
logger = logging.getLogger(__name__)

# 创建全局共享异步 HTTP 客户端，显式设置 15 秒超时防止上游精排服务挂起拖垮问答
rerank_client = httpx.AsyncClient(timeout=15.0)


async def rerank_chunks(
    query: str,
    candidates: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    调用硅基流动 Rerank 接口对粗排候选切片进行交叉编码精排，并执行相关性阈值兜底过滤。
    工程保障：
    1. Fail-Open 降级：若 Rerank 接口超时或异常，记录完整堆栈并直接返回前 top_k 条粗排结果。
    2. 相关性阈值过滤：剔除 relevance_score < settings.rerank_score_threshold 的无关文档，
       防止无关问题强行召回低分资料。
    参数 query: 用户提问
    参数 candidates: 粗排阶段返回的候选切片列表（纯向量或 RRF 融合结果）
    参数 top_k: 精排后最多返回的切片数
    返回值: 精排并经过阈值过滤后的高相关切片列表
    """
    # 若上游未召回任何候选，直接返回空列表，节省一次外部网络请求
    if not candidates:
        return []

    # 拼接硅基流动 Rerank 接口地址，复用 embedding_base_url
    rerank_url = f"{settings.embedding_base_url.rstrip('/')}/rerank"

    # 为每条候选切片构造供 Rerank 模型打分的文本（保留标题上下文以提高判定准确度）
    documents: list[str] = []
    for item in candidates:
        if item["title"]:
            documents.append(f"{item['title']}\n{item['text']}")
        else:
            documents.append(item["text"])

    # 构造请求头与请求体（严禁在日志中打印 Authorization 中的密钥）
    headers = {
        "Authorization": f"Bearer {settings.embedding_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.rerank_model,
        "query": query,
        "documents": documents,
        "top_n": min(top_k, len(documents)),
    }

    try:
        # 异步 POST 请求硅基流动 Rerank 接口
        response = await rerank_client.post(
            rerank_url,
            headers=headers,
            json=payload,
        )
        # 若 HTTP 状态码非 2xx，抛出 HTTPStatusError 进入下方 Fail-Open 降级分支
        response.raise_for_status()
        data = response.json()
    except Exception:
        # Fail-Open 降级：记录完整异常堆栈，直接返回粗排前 top_k 结果，不拖垮主问答流程
        logger.exception("硅基流动 Rerank 调用异常，已触发 Fail-Open 降级")
        return candidates[:top_k]

    raw_results = data.get("results", [])
    if not isinstance(raw_results, list):
        logger.error("Rerank 返回格式异常（缺少 results 列表），已触发 Fail-Open 降级")
        return candidates[:top_k]

    # 按 Rerank 返回的相关性得分重新组装结果，并执行阈值过滤
    reranked: list[RetrievedChunk] = []
    for entry in raw_results:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("index")
        score = entry.get("relevance_score")
        if not isinstance(idx, int) or not isinstance(score, (int, float)):
            continue
        if idx < 0 or idx >= len(candidates):
            continue

        # 核心防幻觉与防无关召回兜底：低于阈值直接剔除
        score_float = float(score)
        if score_float < settings.rerank_score_threshold:
            continue

        original = candidates[idx]
        reranked.append(
            {
                "source": original["source"],
                "title": original["title"],
                "text": original["text"],
                "allowed_roles": list(original["allowed_roles"]),
                "vector_score": original["vector_score"],
                "bm25_score": original["bm25_score"],
                "rrf_score": original["rrf_score"],
                "rerank_score": round(score_float, 4),
            }
        )

    # 按 rerank_score 从高到低排序，确保最相关片段排在最前
    reranked.sort(
        key=lambda chunk: chunk["rerank_score"] if chunk["rerank_score"] is not None else 0.0,
        reverse=True,
    )
    return reranked[:top_k]
