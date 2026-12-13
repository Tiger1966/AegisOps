# 导入标准库：JSON 编解码、日志、高精度计时器、类型定义
import json
import logging
import time
from typing import Any, Literal, TypedDict

# 导入 LangGraph 有向状态图核心组件
from langgraph.graph import END, START, StateGraph

# 导入安全护栏与人工二次审批函数
from app.agent.guardrails import (
    contains_dangerous_injection,
    guard_and_request_ops_action,
)

# 导入官方 MCP stdio 客户端探活函数
from app.agent.mcp_client import ServiceName, call_mcp_health_check

# 导入项目全局配置与共享异步 LLM 客户端
from app.core.config import settings
from app.core.llm import llm_client

# 导入独立审计日志落库函数
from app.db.audit_repo import save_audit_log

# 导入 Milestone 1 混合检索 + Rerank 入口与切片类型
from app.rag.hybrid_retriever import RetrievedChunk
from app.rag.qa import search_knowledge_base

# 定义 Agent 状态机日志记录器
logger = logging.getLogger(__name__)

# 允许 MCP 探活的服务名集合
VALID_MCP_SERVICES: tuple[ServiceName, ...] = ("mysql", "redis", "qdrant", "app")

# 暴露给大模型 Function Calling 的 3 个工具协议定义
# 关键安全设计：search_ops_knowledge 严禁暴露 user_role 参数，角色由服务端运行态强制注入
AGENT_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "search_ops_knowledge",
            "description": (
                "检索 AegisOps 企业安全与运维知识库（只读安全工具，内置当前用户 RBAC 权限隔离、混合检索与 Rerank 精排）。"
                "当需要查询排障手册、错误码处置步骤或安全规范时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要检索的运维问题或精确错误码，例如 'Redis 连接超时排查' 或 'ERR_AEGIS_7042'",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_service_health",
            "description": (
                "通过标准 MCP 协议实时检测基础服务健康状态、响应延迟（ms）与关键运行指标（只读安全工具）。"
                "支持检测 mysql、redis、qdrant、app 四个服务。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service_name": {
                        "type": "string",
                        "enum": ["mysql", "redis", "qdrant", "app"],
                        "description": "待检测的目标服务名",
                    }
                },
                "required": ["service_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_ops_action",
            "description": (
                "发起受安全护栏与人工二次审批保护的高危运维写操作（如重启服务或清理缓存）。"
                "当用户明确要求执行重启服务或清空缓存操作时，必须调用此工具走安全护栏与审批校验，严禁口头跳过。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service_name": {
                        "type": "string",
                        "enum": ["redis", "qdrant", "app"],
                        "description": "目标服务名",
                    },
                    "action": {
                        "type": "string",
                        "enum": ["restart_service", "flush_cache"],
                        "description": "要执行的运维动作",
                    },
                    "reason": {
                        "type": "string",
                        "description": "执行该高危运维动作的原因说明",
                    },
                },
                "required": ["service_name", "action", "reason"],
            },
        },
    },
]


class AgentState(TypedDict):
    """
    LangGraph 排障 Agent 的全局状态定义。
    """

    # 用户原始提问
    query: str
    # 服务端从 JWT 验签解析出的真实用户角色（绝不由模型或前端指定）
    user_role: str
    # 完整对话与工具调用观察消息列表（OpenAI 协议格式）
    messages: list[dict[str, Any]]
    # 当前规划步数计数，用于防工具调用死循环
    step_count: int
    # 允许的最大规划步数（默认 4）
    max_steps: int
    # 工具调用、MCP 探活与安全护栏拦截轨迹列表
    tool_traces: list[dict[str, object]]
    # 知识库检索命中的引用切片列表（按 source 去重）
    sources: list[RetrievedChunk]
    # 若触发管理员高危操作审批，记录待审批单详情
    pending_approval: dict[str, object] | None
    # 最终呈现给用户的中文排障结论
    final_answer: str


def _build_agent_system_prompt(user_role: str) -> str:
    """
    构造 Agent 规划器系统提示词，明确工具职责、引用规范与安全边界。
    """
    return (
        "你是 AegisOps 企业级安全运维排障 Agent。\n"
        f"当前用户角色：{user_role}。\n"
        "你可以使用以下工具协同完成排障任务：\n"
        "1. inspect_service_health：通过 MCP 协议实时检测 mysql / redis / qdrant / app 的健康状态与延迟。\n"
        "2. search_ops_knowledge：检索当前用户权限范围内的企业运维知识库。\n"
        "3. execute_ops_action：发起高危运维写操作（重启服务、清空缓存），该工具内置 RBAC 与人工二次审批护栏。\n\n"
        "严格遵守以下规则：\n"
        "- 当用户要求检查服务状态时，调用 inspect_service_health。\n"
        "- 当用户询问排障方案、错误码或规范时，调用 search_ops_knowledge，并在最终结论中对每个知识库事实标注 [doc_id#chunk_id] 引用标签。\n"
        "- 当用户要求执行重启服务或清空缓存时，必须调用 execute_ops_action 让服务端安全护栏执行权限拦截或生成审批单。\n"
        "- 若工具返回权限不足或安全拦截，请清晰转述拦截原因，不得编造已执行结果。\n"
        "- 若工具返回待审批单号（approval_id），必须在最终回复中明确列出该 approval_id 并提醒管理员确认执行。\n"
        "- 回答保持中文、简洁、结构化。"
    )


def create_initial_agent_state(
    query: str,
    user_role: str,
    max_steps: int = 4,
) -> AgentState:
    """
    初始化 LangGraph Agent 运行状态。
    """
    return {
        "query": query,
        "user_role": user_role,
        "messages": [
            {"role": "system", "content": _build_agent_system_prompt(user_role)},
            {"role": "user", "content": query},
        ],
        "step_count": 0,
        "max_steps": max_steps,
        "tool_traces": [],
        "sources": [],
        "pending_approval": None,
        "final_answer": "",
    }


def _parse_tool_arguments(raw_args: str) -> dict[str, object] | None:
    """
    安全解析大模型返回的 Tool Call JSON 参数；解析失败返回 None 触发重试。
    """
    try:
        parsed = json.loads(raw_args)
        if isinstance(parsed, dict):
            return parsed
        return None
    except json.JSONDecodeError:
        return None


async def planner_node(state: AgentState) -> dict[str, Any]:
    """
    规划节点：
    1. 入口输入层防注入预检（拦截显式命令注入载荷，如 '; rm -rf /'）；
    2. 调用 DeepSeek Tool Calling（含最多 2 次结构化参数解析容错重试）；
    3. 决定继续调用工具还是直接收敛输出最终回答。
    """
    messages = list(state["messages"])
    traces = list(state["tool_traces"])
    step_count = state["step_count"]

    # 首步入口安全护栏：直接拦截包含显式 shell 命令注入特征的恶意输入
    if step_count == 0 and contains_dangerous_injection(state["query"]):
        block_msg = (
            "安全护栏拦截：检测到输入中包含疑似命令注入或高危危险字符（如 ;、&&、|、$( 或 rm -rf），"
            "已拒绝执行任何操作并记录安全审计日志。"
        )
        await save_audit_log(
            user_role=state["user_role"],
            query=state["query"],
            answer=block_msg,
            status="blocked_injection",
            latency_ms=0.0,
        )
        traces.append(
            {
                "step": 1,
                "tool": "input_guardrail",
                "args": {"query_preview": state["query"][:80]},
                "status": "blocked_injection",
                "latency_ms": 0.0,
                "summary": block_msg,
            }
        )
        return {
            "step_count": step_count + 1,
            "tool_traces": traces,
            "final_answer": block_msg,
        }

    # 若已达到最大步数限制，直接交由 finalize_node 强制收敛
    if step_count >= state["max_steps"]:
        return {"step_count": step_count}

    # 调用大模型执行工具规划，若返回的工具参数不是合法 JSON 则最多重试 2 次
    last_assistant_msg: dict[str, Any] = {"role": "assistant", "content": ""}
    for attempt in range(3):
        response = await llm_client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,  # type: ignore[arg-type]
            tools=AGENT_TOOLS,  # type: ignore[arg-type]
            tool_choice="auto",
            temperature=0.1,
            stream=False,
        )
        choice_msg = response.choices[0].message
        raw_tool_calls = choice_msg.tool_calls or []

        if not raw_tool_calls:
            # 模型判断信息已充分，直接给出最终结论
            content = (choice_msg.content or "").strip()
            last_assistant_msg = {"role": "assistant", "content": content}
            messages.append(last_assistant_msg)
            return {
                "messages": messages,
                "step_count": step_count + 1,
                "final_answer": content,
            }

        # 校验本次返回的全部 tool_calls 参数是否为合法 JSON 对象
        all_valid = True
        serialized_calls: list[dict[str, object]] = []
        for tc in raw_tool_calls:
            fn_name = tc.function.name
            fn_args_raw = tc.function.arguments or "{}"
            if _parse_tool_arguments(fn_args_raw) is None:
                all_valid = False
                logger.warning(
                    "大模型 Tool Call 参数 JSON 畸形，准备重试 | attempt=%d | tool=%s",
                    attempt + 1,
                    fn_name,
                )
                break
            serialized_calls.append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": fn_args_raw,
                    },
                }
            )

        if all_valid:
            last_assistant_msg = {
                "role": "assistant",
                "content": choice_msg.content or "",
                "tool_calls": serialized_calls,
            }
            messages.append(last_assistant_msg)
            return {
                "messages": messages,
                "step_count": step_count + 1,
            }

        # 通知模型重新输出合法 JSON 参数
        messages.append(
            {
                "role": "system",
                "content": "你上一次工具调用的 JSON 参数格式不合法，请重新以严格 JSON 对象格式发起工具调用。",
            }
        )

    # 重试 2 次仍无法解析结构化参数时，转入 finalize_node 收敛输出
    return {
        "messages": messages,
        "step_count": state["max_steps"],
    }


async def guardrail_and_tool_node(state: AgentState) -> dict[str, Any]:
    """
    安全护栏与工具执行节点：
    依次解析 planner_node 产出的 tool_calls，强制执行服务端角色注入、MCP 协议探活或高危护栏拦截。
    """
    messages = list(state["messages"])
    traces = list(state["tool_traces"])
    sources = list(state["sources"])
    existing_source_ids = {item["source"] for item in sources}
    pending_approval = state["pending_approval"]

    last_msg = messages[-1] if messages else {}
    tool_calls = last_msg.get("tool_calls", [])
    if not isinstance(tool_calls, list):
        return {}

    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        call_id = str(tc.get("id", ""))
        fn_obj = tc.get("function", {})
        if not isinstance(fn_obj, dict):
            continue
        tool_name = str(fn_obj.get("name", ""))
        args = _parse_tool_arguments(str(fn_obj.get("arguments", "{}"))) or {}

        t0 = time.perf_counter()

        # ----- 工具 1：只读知识库混合检索 + Rerank（服务端强制注入 user_role）-----
        if tool_name == "search_ops_knowledge":
            search_query = str(args.get("query", state["query"])).strip()
            hits = await search_knowledge_base(
                query=search_query,
                user_role=state["user_role"],
                top_k=3,
                candidate_k=10,
                mode="hybrid",
                use_rerank=True,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            for hit in hits:
                if hit["source"] not in existing_source_ids:
                    existing_source_ids.add(hit["source"])
                    sources.append(hit)

            observation = {
                "hits_count": len(hits),
                "results": [
                    {
                        "source": h["source"],
                        "title": h["title"],
                        "rerank_score": h["rerank_score"],
                        "text": h["text"],
                    }
                    for h in hits
                ],
            }
            traces.append(
                {
                    "step": state["step_count"],
                    "tool": "search_ops_knowledge",
                    "args": {"query": search_query, "injected_role": state["user_role"]},
                    "status": "ok",
                    "latency_ms": latency_ms,
                    "summary": f"命中 {len(hits)} 条高相关切片",
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(observation, ensure_ascii=False),
                }
            )

        # ----- 工具 2：标准 MCP 协议只读健康探活 -----
        elif tool_name == "inspect_service_health":
            raw_service = str(args.get("service_name", "")).strip().lower()
            if raw_service not in VALID_MCP_SERVICES:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_obs = {
                    "status": "blocked_validation",
                    "message": f"非法服务名 '{raw_service}'，仅允许探测 {list(VALID_MCP_SERVICES)}",
                }
                traces.append(
                    {
                        "step": state["step_count"],
                        "tool": "inspect_service_health",
                        "args": {"service_name": raw_service},
                        "status": "blocked_validation",
                        "latency_ms": latency_ms,
                        "summary": str(err_obs["message"]),
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(err_obs, ensure_ascii=False),
                    }
                )
            else:
                service_literal: ServiceName = raw_service  # type: ignore[assignment]
                health_report = await call_mcp_health_check(service_literal, timeout_sec=10.0)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                traces.append(
                    {
                        "step": state["step_count"],
                        "tool": "inspect_service_health (MCP)",
                        "args": {"service_name": service_literal},
                        "status": str(health_report.get("status", "unknown")),
                        "latency_ms": latency_ms,
                        "summary": (
                            f"MCP 探活 {service_literal} -> {health_report.get('status')} "
                            f"({health_report.get('latency_ms')}ms)"
                        ),
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(health_report, ensure_ascii=False),
                    }
                )

        # ----- 工具 3：高危写操作（强白名单 + 防注入 + RBAC + 人工二次审批挂起）-----
        elif tool_name == "execute_ops_action":
            guard_result = await guard_and_request_ops_action(
                raw_args=args,
                user_role=state["user_role"],
                original_query=state["query"],
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            guard_status = str(guard_result.get("status", "blocked"))
            guard_message = str(guard_result.get("message", ""))

            maybe_approval = guard_result.get("pending_approval")
            if isinstance(maybe_approval, dict):
                pending_approval = maybe_approval

            traces.append(
                {
                    "step": state["step_count"],
                    "tool": "execute_ops_action",
                    "args": args,
                    "status": guard_status,
                    "latency_ms": latency_ms,
                    "summary": guard_message,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(guard_result, ensure_ascii=False),
                }
            )

        # ----- 未知工具兜底拦截 -----
        else:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_msg = f"安全护栏拦截：禁止调用未注册的工具 '{tool_name}'"
            traces.append(
                {
                    "step": state["step_count"],
                    "tool": tool_name,
                    "args": args,
                    "status": "blocked_unknown_tool",
                    "latency_ms": latency_ms,
                    "summary": err_msg,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps({"allowed": False, "message": err_msg}, ensure_ascii=False),
                }
            )

    return {
        "messages": messages,
        "tool_traces": traces,
        "sources": sources,
        "pending_approval": pending_approval,
    }


async def finalize_node(state: AgentState) -> dict[str, Any]:
    """
    总结收敛节点：
    当达到最大步数或需要基于全部工具结果生成最终中文排障结论时调用。
    """
    if state["final_answer"]:
        return {}

    messages = list(state["messages"])
    messages.append(
        {
            "role": "system",
            "content": (
                "请基于上述全部工具执行结果，直接给出最终中文排障结论。"
                "要求：1. 凡引用知识库事实必须附带 [doc_id#chunk_id] 标签；"
                "2. 若触发了权限拦截或安全护栏，明确说明拦截原因；"
                "3. 若生成了待审批单号（approval_id），务必清晰列出该单号并提示管理员确认执行。"
            ),
        }
    )

    response = await llm_client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,  # type: ignore[arg-type]
        temperature=0.1,
        stream=False,
    )
    final_text = (response.choices[0].message.content or "").strip()
    return {"final_answer": final_text}


def _route_after_planner(
    state: AgentState,
) -> Literal["guardrail_and_tool_node", "finalize_node", "__end__"]:
    """
    planner_node 之后的条件路由函数。
    """
    if state["final_answer"]:
        return "__end__"

    messages = state["messages"]
    last_msg = messages[-1] if messages else {}
    has_tool_calls = bool(last_msg.get("tool_calls"))
    if has_tool_calls and state["step_count"] <= state["max_steps"]:
        return "guardrail_and_tool_node"

    return "finalize_node"


def _route_after_tools(
    state: AgentState,
) -> Literal["planner_node", "finalize_node"]:
    """
    guardrail_and_tool_node 之后的条件路由函数：达到 max_steps 时强制收敛防死循环。
    """
    if state["step_count"] >= state["max_steps"]:
        return "finalize_node"
    return "planner_node"


def build_ops_agent_graph() -> Any:
    """
    编译并返回 AegisOps LangGraph 有向状态图。
    """
    builder: StateGraph[AgentState] = StateGraph(AgentState)
    builder.add_node("planner_node", planner_node)
    builder.add_node("guardrail_and_tool_node", guardrail_and_tool_node)
    builder.add_node("finalize_node", finalize_node)

    builder.add_edge(START, "planner_node")
    builder.add_conditional_edges(
        "planner_node",
        _route_after_planner,
        {
            "guardrail_and_tool_node": "guardrail_and_tool_node",
            "finalize_node": "finalize_node",
            "__end__": END,
        },
    )
    builder.add_conditional_edges(
        "guardrail_and_tool_node",
        _route_after_tools,
        {
            "planner_node": "planner_node",
            "finalize_node": "finalize_node",
        },
    )
    builder.add_edge("finalize_node", END)

    return builder.compile()


# 编译全局复用的 LangGraph Agent 实例
ops_agent_graph = build_ops_agent_graph()
