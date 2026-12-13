# 导入 asyncio，用于并发执行向量检索与 BM25 检索，并将分词计算放到工作线程避免阻塞事件循环
import asyncio

# 导入类型标注工具：Literal 限定检索模式白名单，TypedDict 明确检索结果字典结构
from typing import Literal, TypedDict

# 导入轻量中文分词库 jieba
import jieba

# 导入 Qdrant 数据模型，用于构造与向量检索完全一致的 RBAC Pre-filtering 条件
from qdrant_client import models

# 导入 BM25Okapi 算法实现，用于计算精确关键词相关性得分
from rank_bm25 import BM25Okapi

# 导入项目全局配置（含 qdrant_collection）
from app.core.config import settings

# 复用已有的 Qdrant 异步客户端与带 RBAC 隔离的向量检索函数
from app.rag.vector_store import qdrant_client, search_chunks

# 定义合法的检索模式字面量类型，便于后续 Milestone 2 做“纯向量 vs 混合检索”对比评测
RetrievalMode = Literal["vector", "hybrid"]

# RRF（倒数排名融合）标准平滑常数 k，业界默认取 60
RRF_K = 60

# Qdrant scroll 单页拉取条数，防止大语料下一次性返回过大数据包
SCROLL_PAGE_LIMIT = 256


class RetrievedChunk(TypedDict):
    """
    检索与精排阶段统一流转的切片数据结构，避免松散 dict 导致类型检查报错。
    """

    # 引用溯源标签，格式为 doc_id#chunk_id
    source: str
    # 所属文档标题
    title: str
    # 切片正文内容
    text: str
    # 该文档允许访问的角色列表（用于审计与测试核验）
    allowed_roles: list[str]
    # 稠密向量余弦相似度得分（未在向量路径命中时为 None）
    vector_score: float | None
    # BM25 关键词检索得分（纯向量模式或未在 BM25 路径命中时为 None）
    bm25_score: float | None
    # RRF 倒数排名融合得分（纯向量模式为 None）
    rrf_score: float | None
    # Rerank 精排相关性得分（未启用精排或降级时为 None）
    rerank_score: float | None


def _tokenize(text: str) -> list[str]:
    """
    对中英文混合文本执行分词并做小写归一化，过滤纯空白词元。
    参数 text: 待分词的原始文本
    返回值: 规范化后的词元列表
    """
    # 使用 jieba 精确模式切词，同时兼容中文词组与英文报错码片段
    raw_tokens = jieba.lcut(text)
    tokens: list[str] = []
    for token in raw_tokens:
        cleaned = token.strip().lower()
        if cleaned:
            tokens.append(cleaned)
    return tokens


def _extract_str_list(value: object) -> list[str]:
    """
    将 Qdrant payload 中的角色列表安全转换为显式 list[str]，满足 Pyright 严格类型检查。
    """
    result: list[str] = []
    if isinstance(value, list):
        for item in value:
            result.append(str(item))
    return result


def _extract_float(value: object) -> float | None:
    """
    将对象安全转换为 float；若为 None 或非数值则返回 None。
    """
    if isinstance(value, (int, float)):
        return float(value)
    return None


async def _scroll_authorized_chunks(user_role: str) -> list[RetrievedChunk]:
    """
    通过 Qdrant scroll 接口拉取当前角色有权访问的全部切片（单一事实来源）。
    关键安全设计：与向量检索使用完全相同的 allowed_roles Filter，确保：
    1. 低权限角色在 BM25 路径绝对接触不到高权限语料（零越权泄露）。
    2. 文档删改后以 Qdrant 实时数据为准，BM25 绝不残留幽灵切片。
    参数 user_role: 服务端 JWT 解析出的真实用户角色
    返回值: 当前角色可访问的切片列表
    """
    # 构造 Qdrant 底层 RBAC 过滤条件：payload.allowed_roles 必须包含 user_role
    rbac_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="allowed_roles",
                match=models.MatchValue(value=user_role),
            )
        ]
    )

    chunks: list[RetrievedChunk] = []
    next_offset: object = None

    # 分页滚动拉取，直到 Qdrant 返回的 next_offset 为 None 表示全部拉完
    while True:
        records, next_offset = await qdrant_client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=rbac_filter,
            limit=SCROLL_PAGE_LIMIT,
            offset=next_offset,  # type: ignore[arg-type]
            with_payload=True,
            with_vectors=False,
        )

        for record in records:
            payload = record.payload or {}
            doc_id = str(payload.get("doc_id", ""))
            chunk_id = payload.get("chunk_id", 0)
            chunks.append(
                {
                    "source": f"{doc_id}#{chunk_id}",
                    "title": str(payload.get("title", "")),
                    "text": str(payload.get("text", "")),
                    "allowed_roles": _extract_str_list(payload.get("allowed_roles")),
                    "vector_score": None,
                    "bm25_score": None,
                    "rrf_score": None,
                    "rerank_score": None,
                }
            )

        if next_offset is None:
            break

    return chunks


def _rank_with_bm25(
    query: str,
    corpus_chunks: list[RetrievedChunk],
    top_n: int,
) -> list[RetrievedChunk]:
    """
    在当前角色可见的切片集合上执行 jieba 分词 + BM25Okapi 打分，仅保留得分 > 0 的 Top-N 命中。
    参数 query: 用户提问
    参数 corpus_chunks: 已通过 Qdrant RBAC Filter 过滤后的可见切片
    参数 top_n: 最多返回的命中条数
    返回值: 按 BM25 得分从高到低排序的命中列表
    """
    if not corpus_chunks:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    # 将标题与正文拼接参与 BM25 建索引，确保标题中的关键字或错误码也能被精确命中
    tokenized_corpus: list[list[str]] = []
    for item in corpus_chunks:
        full_text = f"{item['title']} {item['text']}"
        tokenized_corpus.append(_tokenize(full_text))

    # 基于当前可见语料构建 BM25Okapi 打分器
    bm25 = BM25Okapi(tokenized_corpus)
    raw_scores = bm25.get_scores(query_tokens)

    # 仅保留得分严格大于 0 的有效关键词命中，过滤完全无关切片
    scored_hits: list[tuple[float, RetrievedChunk]] = []
    for idx, score_val in enumerate(raw_scores):
        score = float(score_val)
        if score > 0.0:
            chunk_copy: RetrievedChunk = {
                "source": corpus_chunks[idx]["source"],
                "title": corpus_chunks[idx]["title"],
                "text": corpus_chunks[idx]["text"],
                "allowed_roles": list(corpus_chunks[idx]["allowed_roles"]),
                "vector_score": None,
                "bm25_score": round(score, 4),
                "rrf_score": None,
                "rerank_score": None,
            }
            scored_hits.append((score, chunk_copy))

    # 按 BM25 得分从高到低排序并截取前 top_n 条
    scored_hits.sort(key=lambda pair: pair[0], reverse=True)
    return [pair[1] for pair in scored_hits[:top_n]]


async def _vector_search_path(
    query: str,
    user_role: str,
    candidate_k: int,
) -> list[RetrievedChunk]:
    """
    路径 A：调用已有的 Qdrant 向量检索（内置 allowed_roles Pre-filtering），并转换为统一结构。
    """
    raw_hits = await search_chunks(query=query, user_role=user_role, top_k=candidate_k)
    results: list[RetrievedChunk] = []
    for item in raw_hits:
        results.append(
            {
                "source": str(item.get("source", "")),
                "title": str(item.get("title", "")),
                "text": str(item.get("text", "")),
                "allowed_roles": _extract_str_list(item.get("allowed_roles")),
                "vector_score": _extract_float(item.get("score")),
                "bm25_score": None,
                "rrf_score": None,
                "rerank_score": None,
            }
        )
    return results


async def _bm25_search_path(
    query: str,
    user_role: str,
    candidate_k: int,
) -> list[RetrievedChunk]:
    """
    路径 B：带 RBAC Filter 从 Qdrant 拉取可见切片，再在独立线程中执行 jieba + BM25 计算。
    """
    authorized_chunks = await _scroll_authorized_chunks(user_role=user_role)
    if not authorized_chunks:
        return []
    # 将 CPU 密集的 jieba 分词与 BM25 打分放到线程池执行，避免阻塞 FastAPI 异步事件循环
    return await asyncio.to_thread(_rank_with_bm25, query, authorized_chunks, candidate_k)


def _fuse_with_rrf(
    vector_hits: list[RetrievedChunk],
    bm25_hits: list[RetrievedChunk],
    k: int = RRF_K,
) -> list[RetrievedChunk]:
    """
    使用 RRF（Reciprocal Rank Fusion）倒数排名融合算法合并两路召回结果并按 source 去重。
    公式：score = sum(1 / (k + rank))，其中 rank 从 1 开始计算。
    """
    merged_map: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}

    # 累加路径 A（向量检索）的倒数排名分
    for rank, item in enumerate(vector_hits, start=1):
        source = item["source"]
        rrf_scores[source] = rrf_scores.get(source, 0.0) + 1.0 / (k + rank)
        merged_map[source] = {
            "source": source,
            "title": item["title"],
            "text": item["text"],
            "allowed_roles": list(item["allowed_roles"]),
            "vector_score": item["vector_score"],
            "bm25_score": None,
            "rrf_score": None,
            "rerank_score": None,
        }

    # 累加路径 B（BM25 关键词检索）的倒数排名分，并按 doc_id#chunk_id 去重合并得分字段
    for rank, item in enumerate(bm25_hits, start=1):
        source = item["source"]
        rrf_scores[source] = rrf_scores.get(source, 0.0) + 1.0 / (k + rank)
        if source in merged_map:
            merged_map[source]["bm25_score"] = item["bm25_score"]
        else:
            merged_map[source] = {
                "source": source,
                "title": item["title"],
                "text": item["text"],
                "allowed_roles": list(item["allowed_roles"]),
                "vector_score": None,
                "bm25_score": item["bm25_score"],
                "rrf_score": None,
                "rerank_score": None,
            }

    # 将最终融合分写回每条记录，并按融合分从高到低排序
    fused_results: list[RetrievedChunk] = []
    for source, item in merged_map.items():
        item["rrf_score"] = round(rrf_scores[source], 6)
        fused_results.append(item)

    fused_results.sort(
        key=lambda chunk: chunk["rrf_score"] if chunk["rrf_score"] is not None else 0.0,
        reverse=True,
    )
    return fused_results


async def retrieve_chunks(
    query: str,
    user_role: str,
    candidate_k: int = 10,
    mode: RetrievalMode = "hybrid",
) -> list[RetrievedChunk]:
    """
    统一检索入口：支持纯向量检索（vector）或带 RBAC 隔离的混合检索 + RRF 融合（hybrid）。
    参数 query: 用户自然语言提问
    参数 user_role: 服务端 JWT 解析出的真实用户角色
    参数 candidate_k: 每路召回的候选切片数量（默认 10）
    参数 mode: 检索模式，"vector" 为纯向量，"hybrid" 为向量 + BM25 + RRF 融合
    返回值: 排序后的候选切片列表
    """
    # 纯向量模式：仅走路径 A，便于与混合检索做量化对比评测
    if mode == "vector":
        return await _vector_search_path(
            query=query,
            user_role=user_role,
            candidate_k=candidate_k,
        )

    # 混合检索模式：并发执行路径 A（Qdrant 向量）与路径 B（Qdrant RBAC scroll + BM25）
    vector_hits, bm25_hits = await asyncio.gather(
        _vector_search_path(query=query, user_role=user_role, candidate_k=candidate_k),
        _bm25_search_path(query=query, user_role=user_role, candidate_k=candidate_k),
    )

    # 使用 RRF 融合两路排序并去重，返回前 candidate_k 条高优先级候选供后续 Rerank 精排
    fused = _fuse_with_rrf(vector_hits=vector_hits, bm25_hits=bm25_hits)
    return fused[:candidate_k]
