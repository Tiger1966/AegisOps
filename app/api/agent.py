# 导入标准库：异步控制、异步迭代器、JSON 序列化、日志、高精度计时器
import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator

# 导入 FastAPI 路由、依赖注入、HTTP 异常与 SSE 流式响应
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

# 导入 OpenAI 超时异常类
from openai import APITimeoutError

# 导入 Pydantic 模型定义工具
from pydantic import BaseModel, Field

# 导入 LangGraph 状态机与初始状态工厂
from app.agent.graph import create_initial_agent_state, ops_agent_graph

# 导入高危审批单原子消费与执行函数
from app.agent.guardrails import consume_and_execute_approval

# 导入 JWT 鉴权与 RBAC 角色守卫
from app.core.security import get_current_user, require_roles

# 导入独立的 MySQL 审计落库函数与 Redis 限流函数
from app.db.audit_repo import save_audit_log
from app.db.redis_client import check_rate_limit

# 定义 Agent API 日志记录器
logger = logging.getLogger(__name__)

# 创建 Agent 路由组，统一挂载在 /api/v1/agent 前缀下
router = APIRouter(prefix="/api/v1/agent", tags=["AegisOps 排障 Agent"])

# 复用依赖实例
current_user_dependency = Depends(get_current_user)
admin_dependency = Depends(require_roles("admin"))


class AgentChatRequest(BaseModel):
    """
    AegisOps 排障 Agent 流式问答接口请求体模型。
    注意：严禁接收前端传入的 user_role，角色仅来自验签后的 JWT。
    """

    query: str = Field(..., min_length=1, max_length=500, description="运维排障提问或操作指令")
    max_steps: int = Field(default=4, ge=1, le=6, description="Agent 最大规划步数，防止死循环")


async def _agent_sse_stream(
    query: str,
    user_role: str,
    max_steps: int,
) -> AsyncIterator[str]:
    """
    驱动 LangGraph 状态机并按 SSE 协议实时推送：
    - event: trace    每步工具调用 / MCP 探活 / 安全护栏拦截轨迹
    - event: sources  知识库引用切片列表
    - event: approval 待管理员二次确认的高危审批单
    - data: {"token": "..."} 最终中文排障结论流式片段
    - data: [DONE]    流式结束标记
    """
    start = time.perf_counter()
    sent_trace_count = 0
    sent_sources_count = 0
    approval_sent = False
    final_answer = ""
    final_status = "success"

    try:
        initial_state = create_initial_agent_state(
            query=query,
            user_role=user_role,
            max_steps=max_steps,
        )

        # 按节点增量更新流式消费 LangGraph 状态机执行过程
        async for update in ops_agent_graph.astream(initial_state, stream_mode="updates"):
            if not isinstance(update, dict):
                continue

            for node_output in update.values():
                if not isinstance(node_output, dict):
                    continue

                # 1. 实时推送新增的工具调用 / MCP / 护栏拦截轨迹
                traces = node_output.get("tool_traces")
                if isinstance(traces, list) and len(traces) > sent_trace_count:
                    for trace in traces[sent_trace_count:]:
                        trace_payload = json.dumps(trace, ensure_ascii=False)
                        yield f"event: trace\ndata: {trace_payload}\n\n"
                        trace_status = str(trace.get("status", ""))
                        if trace_status.startswith("blocked_"):
                            final_status = trace_status
                    sent_trace_count = len(traces)

                # 2. 推送最新知识库引用源
                sources = node_output.get("sources")
                if isinstance(sources, list) and len(sources) > sent_sources_count:
                    sources_payload = json.dumps(sources, ensure_ascii=False)
                    yield f"event: sources\ndata: {sources_payload}\n\n"
                    sent_sources_count = len(sources)

                # 3. 如触发高危审批，立即推送 approval 事件供前端展示确认按钮
                pending_approval = node_output.get("pending_approval")
                if isinstance(pending_approval, dict) and not approval_sent:
                    approval_payload = json.dumps(pending_approval, ensure_ascii=False)
                    yield f"event: approval\ndata: {approval_payload}\n\n"
                    approval_sent = True
                    final_status = "pending_approval"

                # 4. 捕获最终排障回答
                maybe_answer = node_output.get("final_answer")
                if isinstance(maybe_answer, str) and maybe_answer:
                    final_answer = maybe_answer

        # 若全程未命中知识库，也补发一次空 sources 列表保持前端协议一致
        if sent_sources_count == 0:
            yield "event: sources\ndata: []\n\n"

        if not final_answer:
            final_answer = "本次排障任务已完成，但未生成可展示结论，请检查工具调用轨迹。"

        # 按小块流式推送最终回答文本，保持与 RAG SSE 协议一致的 data: {"token": "..."} 格式
        chunk_size = 24
        for idx in range(0, len(final_answer), chunk_size):
            token_piece = final_answer[idx : idx + chunk_size]
            token_payload = json.dumps({"token": token_piece}, ensure_ascii=False)
            yield f"data: {token_payload}\n\n"

        yield "data: [DONE]\n\n"

        # 异步写入 MySQL chat_audit_logs 审计表
        await save_audit_log(
            user_role=user_role,
            query=query,
            answer=final_answer,
            status=final_status,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    except asyncio.CancelledError:
        logger.info("Agent 流式请求被客户端主动断连取消 | role=%s", user_role)
        raise
    except APITimeoutError:
        logger.error("Agent 调用大模型响应超时 | role=%s", user_role)
        await save_audit_log(
            user_role=user_role,
            query=query,
            answer=final_answer,
            status="timeout",
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )
        err_payload = json.dumps(
            {"error": "排障 Agent 大模型响应超时，请稍后重试"},
            ensure_ascii=False,
        )
        yield f"event: error\ndata: {err_payload}\n\n"
    except Exception:
        logger.exception("Agent 流式执行发生未知异常 | role=%s", user_role)
        await save_audit_log(
            user_role=user_role,
            query=query,
            answer=final_answer,
            status="error",
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )
        err_payload = json.dumps(
            {"error": "排障 Agent 服务暂时不可用，请稍后重试"},
            ensure_ascii=False,
        )
        yield f"event: error\ndata: {err_payload}\n\n"
    finally:
        logger.info("Agent 流式请求结束 | role=%s | status=%s", user_role, final_status)


@router.post("/chat/stream")
async def stream_agent_chat(
    req: AgentChatRequest,
    current_user: dict = current_user_dependency,
) -> StreamingResponse:
    """
    AegisOps LangGraph 排障 Agent 流式对话接口（需登录 + Redis 限流）。
    """
    role = str(current_user["role"])
    await check_rate_limit(role, limit=5, window_sec=60)

    return StreamingResponse(
        _agent_sse_stream(
            query=req.query,
            user_role=role,
            max_steps=req.max_steps,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/approve/{approval_id}")
async def approve_ops_action(
    approval_id: str,
    current_user: dict = admin_dependency,
) -> dict[str, object]:
    """
    管理员二次确认高危运维审批单接口（仅 admin 可调用，支持幂等消费防重放）。
    """
    username = str(current_user.get("username", "admin"))
    role = str(current_user.get("role", "admin"))

    outcome, result = await consume_and_execute_approval(
        approval_id=approval_id,
        approver_username=username,
        approver_role=role,
    )

    if outcome == "replayed":
        raise HTTPException(
            status_code=409,
            detail=f"审批单 {approval_id} 已被消费执行，禁止重放",
        )
    if outcome == "not_found" or result is None:
        raise HTTPException(
            status_code=404,
            detail=f"审批单 {approval_id} 不存在或已过期",
        )

    return result
