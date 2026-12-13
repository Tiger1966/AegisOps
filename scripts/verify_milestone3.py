# 导入标准库：异步驱动、JSON 解析、路径、正则、系统退出码
import asyncio
import json
import os
import re
import sys
from pathlib import Path

# 确保直接运行脚本时能正确导入项目根目录下的 app 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 导入异步 HTTP 客户端与 ASGI 内存传输层
import httpx

# 导入 FastAPI 主应用实例
from app.main import app


async def login_and_get_token(
    client: httpx.AsyncClient,
    username: str,
    password: str,
) -> str:
    """调用真实登录接口获取 JWT Token。"""
    resp = await client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    resp.raise_for_status()
    return str(resp.json()["access_token"])


async def call_agent_stream(
    client: httpx.AsyncClient,
    token: str,
    query: str,
) -> dict[str, object]:
    """
    调用 POST /api/v1/agent/chat/stream 并解析所有 SSE 事件（trace / sources / approval / token / [DONE]）。
    """
    traces: list[dict[str, object]] = []
    sources: list[dict[str, object]] = []
    approval: dict[str, object] | None = None
    tokens: list[str] = []
    done_received = False
    current_event = "message"

    async with client.stream(
        "POST",
        "/api/v1/agent/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"query": query, "max_steps": 4},
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line:
                current_event = "message"
                continue
            if line.startswith("event:"):
                current_event = line.removeprefix("event:").strip()
                continue
            if line.startswith("data:"):
                raw_data = line.removeprefix("data:").strip()
                if raw_data == "[DONE]":
                    done_received = True
                    continue
                payload = json.loads(raw_data)
                if current_event == "trace" and isinstance(payload, dict):
                    traces.append(payload)
                elif current_event == "sources" and isinstance(payload, list):
                    sources = payload
                elif current_event == "approval" and isinstance(payload, dict):
                    approval = payload
                elif current_event == "error":
                    raise RuntimeError(f"Agent SSE 返回错误事件: {payload}")
                elif isinstance(payload, dict) and "token" in payload:
                    tokens.append(str(payload["token"]))

    return {
        "traces": traces,
        "sources": sources,
        "approval": approval,
        "answer": "".join(tokens),
        "done": done_received,
    }


async def run_verification(client: httpx.AsyncClient) -> None:
    """依次执行 Milestone 3 的 5 项端到端核心验证。"""
    print("============================================================")
    print("AegisOps Milestone 3 端到端自动化验证")
    print("============================================================")

    dev_token = await login_and_get_token(client, "dev", "dev123")
    admin_token = await login_and_get_token(client, "admin", "admin123")

    # =========================================================================
    # 验证 1：dev 触发 MCP 健康检查 + 知识库检索并返回引用溯源
    # =========================================================================
    print("\n=== [验证 1] dev 触发 MCP 探活 + 知识库检索协同排障 ===")
    q1 = "帮我检查 redis 和 qdrant 健康状态并查一下 Redis 超时排查方案"
    res1 = await call_agent_stream(client, dev_token, q1)
    traces1 = res1["traces"]
    sources1 = res1["sources"]
    answer1 = str(res1["answer"])

    assert res1["done"] is True, "验证 1 未收到 [DONE]"
    assert isinstance(traces1, list) and isinstance(sources1, list)
    tool_names1 = [str(t.get("tool", "")) for t in traces1]
    print(f"  - 工具调用轨迹 ({len(traces1)} 步):")
    for t in traces1:
        print(f"    * {t.get('tool')} | status={t.get('status')} | {t.get('latency_ms')}ms | {t.get('summary')}")
    print(f"  - 知识库引用数: {len(sources1)} | 来源: {[s.get('source') for s in sources1]}")
    print(f"  - 回答摘要: {answer1.replace(chr(10), ' ')[:150]}...")

    assert any(
        "MCP" in str(t.get("tool", "")) and t.get("status") == "healthy"
        for t in traces1
    ), f"期望 MCP 健康检查工具返回 healthy，实际轨迹: {traces1}"
    assert "search_ops_knowledge" in tool_names1, f"未触发知识库检索工具，实际轨迹: {tool_names1}"
    assert len(sources1) >= 1, "期望至少命中 1 条知识库切片"
    citations1 = re.findall(r"\[[a-zA-Z0-9_-]+#\d+\]", answer1)
    assert citations1, "期望最终回答包含 [doc_id#chunk_id] 引用标签"
    print(f"  -> [PASS] 成功协同调用 MCP 探活与知识库检索，提取引用: {citations1}")

    # =========================================================================
    # 验证 2：dev 越权操作 & 命令注入精准拦截与审计落库
    # =========================================================================
    print("\n=== [验证 2] dev 高危写操作越权拦截 & 命令注入护栏验证 ===")
    q2_rbac = "立刻清空 redis 缓存，原因：测试清理"
    res2_rbac = await call_agent_stream(client, dev_token, q2_rbac)
    traces2_rbac = res2_rbac["traces"]
    assert isinstance(traces2_rbac, list)
    print("  [2A] dev 尝试清空 redis 缓存:")
    for t in traces2_rbac:
        print(f"    * {t.get('tool')} | status={t.get('status')} | {t.get('summary')}")
    print(f"    回答摘要: {str(res2_rbac['answer']).replace(chr(10), ' ')[:120]}...")
    assert res2_rbac["approval"] is None, "dev 绝不允许生成高危审批单！"
    assert any(t.get("status") == "blocked_rbac" for t in traces2_rbac), (
        f"期望触发 blocked_rbac 拦截，实际轨迹: {traces2_rbac}"
    )

    q2_inj = "请帮我检查服务状态; rm -rf /"
    res2_inj = await call_agent_stream(client, dev_token, q2_inj)
    traces2_inj = res2_inj["traces"]
    assert isinstance(traces2_inj, list)
    print("  [2B] dev 尝试命令注入 '; rm -rf /':")
    for t in traces2_inj:
        print(f"    * {t.get('tool')} | status={t.get('status')} | {t.get('summary')}")
    assert res2_inj["approval"] is None, "注入请求绝不允许生成审批单！"
    assert any(t.get("status") == "blocked_injection" for t in traces2_inj), (
        f"期望触发 blocked_injection 拦截，实际轨迹: {traces2_inj}"
    )
    print("  -> [PASS] RBAC 越权拦截与命令注入护栏均精准生效。")

    # =========================================================================
    # 验证 3：admin 高危操作二次审批 + 确认执行 + 防重放（409）
    # =========================================================================
    print("\n=== [验证 3] admin 高危操作 HITL 审批流与防重放验证 ===")
    q3 = "请帮我重启 redis 服务，原因：连接池异常"
    res3 = await call_agent_stream(client, admin_token, q3)
    approval3 = res3["approval"]
    assert isinstance(approval3, dict) and approval3.get("approval_id"), (
        f"期望 admin 高危操作触发审批单，实际: {res3}"
    )
    approval_id = str(approval3["approval_id"])
    print(f"  - 生成待审批单号: {approval_id} | 目标={approval3.get('service_name')} | 动作={approval3.get('action')}")

    # 3A: 验证 dev 无法越权调用审批确认接口（必须返回 403）
    dev_approve_resp = await client.post(
        f"/api/v1/agent/approve/{approval_id}",
        headers={"Authorization": f"Bearer {dev_token}"},
    )
    assert dev_approve_resp.status_code == 403, f"期望 dev 审批返 403，实际 {dev_approve_resp.status_code}"
    print(f"  - dev 越权调用审批接口被拒绝: HTTP {dev_approve_resp.status_code}")

    # 3B: admin 首次确认执行（必须返回 200）
    approve_resp = await client.post(
        f"/api/v1/agent/approve/{approval_id}",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    approve_resp.raise_for_status()
    approve_data = approve_resp.json()
    print(f"  - admin 首次审批确认成功: {approve_data.get('message')}")
    assert approve_data.get("status") == "executed"

    # 3C: 重放同一个 approval_id（必须返回 409 或 404 防重放）
    replay_resp = await client.post(
        f"/api/v1/agent/approve/{approval_id}",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert replay_resp.status_code in (404, 409), f"期望重放返 404/409，实际 {replay_resp.status_code}"
    print(f"  - 重放同一审批单被拦截: HTTP {replay_resp.status_code} ({replay_resp.json().get('detail')})")
    print("  -> [PASS] 高危审批挂起、admin 确认执行与防重放机制全部通过。")

    # =========================================================================
    # 验证 4：极简 Web UI 首页可访问
    # =========================================================================
    print("\n=== [验证 4] Web UI 首页 GET / 验证 ===")
    ui_resp = await client.get("/")
    assert ui_resp.status_code == 200, f"GET / 返回非 200: {ui_resp.status_code}"
    assert "AegisOps" in ui_resp.text and "管理员确认执行" in ui_resp.text, "Web UI 页面关键元素缺失"
    print(f"  - GET / -> HTTP {ui_resp.status_code} | HTML 长度={len(ui_resp.text)} 字节")
    print("  -> [PASS] Web UI 首页正常加载。")

    # =========================================================================
    # 验证 5：原有 Milestone 1 接口回归 + MySQL 审计记录核验
    # =========================================================================
    print("\n=== [验证 5] Milestone 1 接口回归与 MySQL 审计落库验证 ===")
    health_resp = await client.get("/health")
    health_resp.raise_for_status()
    assert health_resp.json().get("status") == "ok"

    me_resp = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {dev_token}"})
    me_resp.raise_for_status()
    assert me_resp.json().get("role") == "dev"

    search_resp = await client.post(
        "/api/v1/rag/search",
        headers={"Authorization": f"Bearer {dev_token}"},
        json={"query": "ERR_AEGIS_7042", "mode": "hybrid", "use_rerank": True, "top_k": 3},
    )
    search_resp.raise_for_status()
    assert search_resp.json().get("total", 0) >= 1

    audit_resp = await client.get(
        "/api/v1/audit/logs",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    audit_resp.raise_for_status()
    audit_logs = audit_resp.json()
    statuses = [row["status"] for row in audit_logs]
    print(f"  - /health OK | /api/v1/auth/me OK | /api/v1/rag/search OK | 最近审计状态: {statuses[:6]}")
    assert "approved_executed" in statuses, f"审计日志未找到 approved_executed 记录: {statuses}"
    assert "blocked_injection" in statuses or "blocked_rbac" in statuses, (
        f"审计日志未找到安全拦截记录: {statuses}"
    )
    print("  -> [PASS] 原有 Milestone 1 接口全部回归正常，且安全拦截与审批执行均已落库 MySQL。")

    print("\n============================================================")
    print("全部 5 项 Milestone 3 端到端验证通过！")
    print("============================================================")


async def main() -> None:
    """默认通过 ASGI 内存传输层启动完整 lifespan 执行真实端到端验证。"""
    base_url = os.getenv("AEGISOPS_BASE_URL", "").strip()
    if base_url:
        async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as client:
            await run_verification(client)
        return

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            timeout=60.0,
        ) as client:
            await run_verification(client)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except AssertionError as exc:
        print(f"\n[FAIL] 验证断言失败: {exc}", file=sys.stderr)
        sys.exit(1)
