# 导入异步标准库（用于捕获客户端断连取消异常）
import asyncio

# 导入 JSON 序列化模块（用于封装 SSE 数据载荷）
import json

# 导入日志模块（服务端记录完整异常堆栈，向客户端隐藏内部实现）
import logging

# 导入高精度计时器（用于计算 RAG 问答端到端耗时并写入 MySQL 审计表）
import time

# 导入异步迭代器类型标注
from collections.abc import AsyncIterator

# 导入 OpenAI 超时异常类
from openai import APITimeoutError

# 导入项目全局配置（含 llm_model）
from app.core.config import settings

# 导入全局单例异步 LLM 客户端
from app.core.llm import llm_client

# 导入独立的 MySQL 审计日志落库函数（杜绝与 main.py 的循环导入）
from app.db.audit_repo import save_audit_log

# 导入混合检索入口与类型定义
from app.rag.hybrid_retriever import RetrievalMode, RetrievedChunk, retrieve_chunks

# 导入硅基流动 Rerank 精排与阈值过滤函数
from app.rag.reranker import rerank_chunks

# 定义 RAG 问答模块专属日志记录器
logger = logging.getLogger(__name__)

# 当精排阈值过滤后无高相关参考资料时的统一安全拒答文案
NO_CONTEXT_REFUSAL_TEXT = "当前权限范围内的知识库未检索到高相关参考资料，无法回答该问题。"


async def search_knowledge_base(
    query: str,
    user_role: str,
    top_k: int = 3,
    candidate_k: int = 10,
    mode: RetrievalMode = "hybrid",
    use_rerank: bool = True,
) -> list[RetrievedChunk]:
    """
    执行完整的 RAG 检索流水线：RBAC 隔离粗排（纯向量或混合+RRF）→ 可选 Rerank 精排与阈值过滤。
    参数 query: 用户提问
    参数 user_role: 服务端 JWT 解析出的真实角色
    参数 top_k: 最终返回的切片条数
    参数 candidate_k: 粗排每路召回的候选数量
    参数 mode: 检索模式（"vector" 或 "hybrid"）
    参数 use_rerank: 是否启用硅基流动 Rerank 精排与阈值兜底
    返回值: 最终排序后的切片列表
    """
    # 第一步：根据指定模式执行带 RBAC 隔离的粗排召回
    candidates = await retrieve_chunks(
        query=query,
        user_role=user_role,
        candidate_k=candidate_k,
        mode=mode,
    )
    if not candidates:
        return []

    # 第二步：若开启精排，则执行 Rerank 交叉打分与相关性阈值过滤；否则直接截取粗排前 top_k
    if use_rerank:
        return await rerank_chunks(query=query, candidates=candidates, top_k=top_k)

    return candidates[:top_k]


def _build_rag_messages(
    query: str,
    user_role: str,
    hits: list[RetrievedChunk],
) -> list[dict[str, str]]:
    """
    组装严格防幻觉与强制引用溯源 [doc_id#chunk_id] 的大模型消息列表。
    """
    # 按编号拼接每条精排命中的参考资料，显式标出 [doc_id#chunk_id] 来源标签
    context_blocks: list[str] = []
    for item in hits:
        block = (
            f"来源标签：[{item['source']}]\n"
            f"文档标题：{item['title']}\n"
            f"正文内容：{item['text']}"
        )
        context_blocks.append(block)

    context_text = "\n\n---\n\n".join(context_blocks)

    # 系统提示词：硬性约束模型仅基于参考资料作答、禁止编造、强制附带 [doc_id#chunk_id] 引用
    system_prompt = (
        "你是 AegisOps 企业级安全知识库与运维排障助手。"
        f"当前用户角色：{user_role}。\n"
        "请严格遵守以下回答规范：\n"
        "1. 只能依据下方【参考资料】中的事实作答，严禁编造或推测资料之外的口令、IP、步骤或配置。\n"
        "2. 每个关键结论后面都必须使用方括号标注精确来源标签，格式严格为 [doc_id#chunk_id]（例如 [ops-dev-001#0]）。\n"
        "3. 如果【参考资料】仅覆盖部分问题，请仅回答有依据的部分，并明确说明其余部分在当前权限知识库中未检索到。\n"
        "4. 回答保持简洁、清晰、分点说明。"
    )

    user_prompt = f"【参考资料】\n{context_text}\n\n【用户问题】\n{query}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def rag_chat_stream(
    query: str,
    user_role: str,
    top_k: int = 3,
    candidate_k: int = 10,
    mode: RetrievalMode = "hybrid",
    use_rerank: bool = True,
) -> AsyncIterator[str]:
    """
    RAG 流式问答核心生成器（SSE 协议）：
    1. 先推送 event: sources 事件，把精排后的结构化引用列表发给前端/调用方。
    2. 若精排过滤后命中为空，直接返回安全拒答文案并发送 [DONE]，绝不调用 LLM 编造答案。
    3. 若有命中，以 temperature=0.1 流式调用 DeepSeek 推送 token 并在结束后异步写 MySQL 审计日志。
    """
    start = time.perf_counter()
    chunks: list[str] = []

    try:
        # 第一步：执行 RBAC 检索与精排
        hits = await search_knowledge_base(
            query=query,
            user_role=user_role,
            top_k=top_k,
            candidate_k=candidate_k,
            mode=mode,
            use_rerank=use_rerank,
        )

        # 第二步：先通过自定义 SSE 事件推送精排后的结构化引用列表
        sources_payload = json.dumps(hits, ensure_ascii=False)
        yield f"event: sources\ndata: {sources_payload}\n\n"

        # 第三步：阈值过滤后无高相关资料时，直接触发安全拒答并落库审计，不调用大模型
        if not hits:
            refusal_payload = json.dumps(
                {"token": NO_CONTEXT_REFUSAL_TEXT},
                ensure_ascii=False,
            )
            yield f"data: {refusal_payload}\n\n"
            yield "data: [DONE]\n\n"
            await save_audit_log(
                user_role=user_role,
                query=query,
                answer=NO_CONTEXT_REFUSAL_TEXT,
                status="refused",
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            return

        # 第四步：组装严格防幻觉与强制引用溯源 Prompt，并以低温度 temperature=0.1 流式调用大模型
        messages = _build_rag_messages(query=query, user_role=user_role, hits=hits)
        stream = await llm_client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0.1,
            stream=True,
        )

        # 逐块消费大模型增量 Token 并按 SSE 标准格式实时推送
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                chunks.append(delta)
                token_payload = json.dumps({"token": delta}, ensure_ascii=False)
                yield f"data: {token_payload}\n\n"

        # 推送流结束标记，并异步写入成功审计日志
        yield "data: [DONE]\n\n"
        await save_audit_log(
            user_role=user_role,
            query=query,
            answer="".join(chunks),
            status="success",
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    except asyncio.CancelledError:
        # 客户端主动断连时记录日志并重新抛出，确保协程按 asyncio 规范中止
        logger.info("RAG 流式请求被客户端主动取消 | role=%s", user_role)
        raise
    except APITimeoutError:
        # 大模型响应超时：记录服务端日志、写 timeout 审计，并返回脱敏错误（防 CWE-209）
        logger.error("RAG 问答大模型响应超时 | role=%s", user_role)
        await save_audit_log(
            user_role=user_role,
            query=query,
            answer="".join(chunks),
            status="timeout",
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        err_payload = json.dumps(
            {"error": "大模型响应超时，请稍后重试"},
            ensure_ascii=False,
        )
        yield f"event: error\ndata: {err_payload}\n\n"
    except Exception:
        # 未知异常：服务端打印完整堆栈便于排障，客户端仅收到脱敏错误提示
        logger.exception("RAG 流式问答发生未知异常 | role=%s", user_role)
        await save_audit_log(
            user_role=user_role,
            query=query,
            answer="".join(chunks),
            status="error",
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        err_payload = json.dumps(
            {"error": "知识库问答服务暂时不可用，请稍后重试"},
            ensure_ascii=False,
        )
        yield f"event: error\ndata: {err_payload}\n\n"
    finally:
        logger.info("RAG 流式问答请求结束 | role=%s", user_role)
