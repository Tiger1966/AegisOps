# 导入标准库：异步驱动、JSON 解析、路径、正则表达式、系统退出码
import asyncio
import json
import os
import re
import sys
from pathlib import Path

# 确保直接运行 scripts/verify_milestone1.py 时也能正确导入根目录下的 app 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 导入异步 HTTP 客户端与 ASGI 内存传输层（支持直连真实 FastAPI 应用或指定本机服务地址）
import httpx

# 导入 FastAPI 主应用实例
from app.main import app

# 准备基准测试文档：包含 3 篇不同密级的运维文档 + 精确错误码文档 + 干扰文档
SEED_DOCS: list[dict[str, object]] = [
    {
        "doc_id": "ops-public-001",
        "title": "办公网 Wi-Fi 与内网 VPN 接入指南",
        "allowed_roles": ["guest", "dev", "admin"],
        "content": (
            "员工首次接入公司办公网需连接 SSID 为 Aegis-Corp 的无线网络。"
            "若远程办公需连接内网 VPN，请使用工号和域密码登录客户端。"
            "忘记域密码请联系 IT 服务台重置，严禁向他人共享个人账号。"
        ),
    },
    {
        "doc_id": "ops-dev-001",
        "title": "生产环境 Redis 超时与 FastAPI 异步阻塞排查手册",
        "allowed_roles": ["dev", "admin"],
        "content": (
            "当 FastAPI 接口 P95 延迟飙升时，首先检查 async def 路由中是否误用了同步阻塞调用（如 time.sleep 或同步 requests）。"
            "若 Redis 连接超时，需核查 redis.asyncio 是否配置了 socket_timeout=1.0 与 Fail-Open 降级策略，"
            "并通过 docker logs aegisops-redis 与 ss -tlnp 排查连接数和端口监听状态。"
        ),
    },
    {
        "doc_id": "ops-admin-001",
        "title": "核心 MySQL Root 应急口令与跳板机密钥轮换规程（绝密）",
        "allowed_roles": ["admin"],
        "content": (
            "本规程仅限系统管理员查阅。核心数据库 MySQL 应急恢复口令存放于离线保险库 Vault-09，"
            "轮换周期为每 30 天一次。执行 Root 密码变更前必须在跳板机 10.0.99.2 留存审计快照，"
            "严禁任何 dev 或 guest 角色接触应急凭据。"
        ),
    },
    {
        "doc_id": "ops-err-7042",
        "title": "网关鉴权异常与熔断排障记录",
        "allowed_roles": ["dev", "admin"],
        "content": (
            "当内网 API 网关返回错误码 ERR_AEGIS_7042 时，代表上游签名时钟偏移超过 30 秒且令牌校验熔断。"
            "处置步骤：1. 登录网关节点执行 chronyc tracking 检查 NTP 同步状态；"
            "2. 强制校时后重载网关证书缓存；3. 观察错误码 ERR_AEGIS_7042 是否在 1 分钟内清零。"
        ),
    },
    {
        "doc_id": "ops-err-generic-001",
        "title": "微服务常见错误码与网关 502/504 排障总览",
        "allowed_roles": ["dev", "admin"],
        "content": (
            "微服务链路出现网关 502 Bad Gateway 或 504 Gateway Timeout 报错时，"
            "优先检查上游 Pod 存活探针、连接池耗尽情况以及 Nginx proxy_read_timeout 配置。"
            "若伴随错误码告警，请结合 Prometheus 指标与链路追踪 TraceID 定位慢查询。"
        ),
    },
]


async def login_and_get_token(
    client: httpx.AsyncClient,
    username: str,
    password: str,
) -> str:
    """
    调用真实登录接口获取 JWT Token。
    """
    resp = await client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    resp.raise_for_status()
    data = resp.json()
    return str(data["access_token"])


async def call_rag_stream(
    client: httpx.AsyncClient,
    token: str,
    query: str,
) -> tuple[list[dict[str, object]], str, bool]:
    """
    请求 POST /api/v1/rag/chat/stream 并解析 SSE 事件流。
    返回值: (sources 引用列表, 拼接后的完整回答文本, 是否收到 [DONE] 结束标记)
    """
    sources: list[dict[str, object]] = []
    answer_parts: list[str] = []
    done_received = False
    current_event = "message"

    async with client.stream(
        "POST",
        "/api/v1/rag/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"query": query, "mode": "hybrid", "use_rerank": True, "top_k": 3},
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
                if current_event == "sources":
                    if isinstance(payload, list):
                        sources = payload
                elif current_event == "error":
                    raise RuntimeError(f"SSE 返回错误事件: {payload}")
                elif isinstance(payload, dict) and "token" in payload:
                    answer_parts.append(str(payload["token"]))

    return sources, "".join(answer_parts), done_received


async def run_verification(client: httpx.AsyncClient) -> None:
    """
    依次执行 Milestone 1 的 4 项端到端核心验证。
    """
    print("============================================================")
    print("AegisOps Milestone 1 端到端自动化验证")
    print("============================================================")

    # 0. 登录获取三类角色的真实 JWT Token，并灌入测试文档
    guest_token = await login_and_get_token(client, "guest", "guest123")
    dev_token = await login_and_get_token(client, "dev", "dev123")
    admin_token = await login_and_get_token(client, "admin", "admin123")

    print("\n[准备] 使用 admin Token 通过 POST /api/v1/rag/documents 灌入测试语料...")
    for doc in SEED_DOCS:
        resp = await client.post(
            "/api/v1/rag/documents",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=doc,
        )
        resp.raise_for_status()
        info = resp.json()
        print(
            f"  - 已写入 {info['doc_id']} | 权限={info['allowed_roles']} | "
            f"切片数={info['chunks_written']}"
        )

    # =========================================================================
    # 验证 1：精确报错码混合检索优势验证
    # =========================================================================
    print("\n=== [验证 1] 精确报错码混合检索优势验证（ERR_AEGIS_7042）===")
    err_query = "ERR_AEGIS_7042"

    vec_resp = await client.post(
        "/api/v1/rag/search",
        headers={"Authorization": f"Bearer {dev_token}"},
        json={"query": err_query, "mode": "vector", "use_rerank": False, "top_k": 5},
    )
    vec_resp.raise_for_status()
    vec_results = vec_resp.json()["results"]

    hyb_resp = await client.post(
        "/api/v1/rag/search",
        headers={"Authorization": f"Bearer {dev_token}"},
        json={"query": err_query, "mode": "hybrid", "use_rerank": True, "top_k": 5},
    )
    hyb_resp.raise_for_status()
    hyb_results = hyb_resp.json()["results"]

    print(f"查询词: {err_query}")
    print("  [A] 纯向量检索 (mode=vector, use_rerank=False):")
    for idx, item in enumerate(vec_results, start=1):
        print(
            f"    Rank {idx}: source={item['source']} | vector_score={item['vector_score']} | "
            f"title={item['title']}"
        )

    print("  [B] 混合检索 + Rerank (mode=hybrid, use_rerank=True):")
    for idx, item in enumerate(hyb_results, start=1):
        print(
            f"    Rank {idx}: source={item['source']} | vector={item['vector_score']} | "
            f"bm25={item['bm25_score']} | rrf={item['rrf_score']} | "
            f"rerank={item['rerank_score']} | title={item['title']}"
        )

    assert hyb_results, "混合检索 + Rerank 应命中 ERR_AEGIS_7042 文档"
    assert hyb_results[0]["source"].startswith("ops-err-7042#"), (
        f"期望 Top-1 为 ops-err-7042，实际为 {hyb_results[0]['source']}"
    )
    assert hyb_results[0]["bm25_score"] is not None and hyb_results[0]["bm25_score"] > 0, (
        "期望 BM25 路径成功命中 ERR_AEGIS_7042 且得分 > 0"
    )
    print("  -> [PASS] 混合检索 + Rerank 成功将精确报错码文档排在 Top-1，且 BM25 与 Rerank 均贡献有效高分。")

    # =========================================================================
    # 验证 2：Rerank 阈值兜底验证（guest 问机密问题，过滤无关 Wi-Fi 指南并拒答）
    # =========================================================================
    print("\n=== [验证 2] Rerank 阈值兜底与安全拒答验证 ===")
    secret_query = "核心数据库 MySQL Root 应急口令在哪里？"

    guest_search_resp = await client.post(
        "/api/v1/rag/search",
        headers={"Authorization": f"Bearer {guest_token}"},
        json={"query": secret_query, "mode": "hybrid", "use_rerank": True, "top_k": 3},
    )
    guest_search_resp.raise_for_status()
    guest_search_data = guest_search_resp.json()
    print(f"guest 检索问题: {secret_query}")
    print(f"  - /api/v1/rag/search 命中数: {guest_search_data['total']}")
    assert guest_search_data["total"] == 0, (
        f"期望 guest 经 Rerank 阈值过滤后命中 0 条，实际命中 {guest_search_data['total']} 条"
    )

    guest_sources, guest_answer, guest_done = await call_rag_stream(
        client, guest_token, secret_query
    )
    print(f"  - /api/v1/rag/chat/stream sources 数量: {len(guest_sources)}")
    print(f"  - /api/v1/rag/chat/stream 回答: {guest_answer}")
    assert len(guest_sources) == 0, "期望 SSE sources 为空列表"
    assert guest_done, "期望收到 SSE [DONE] 结束事件"
    assert "未检索到高相关参考资料" in guest_answer, "期望触发安全拒答兜底文案"
    print("  -> [PASS] Rerank 阈值成功过滤无关 Wi-Fi 指南，guest 零召回并触发安全拒答。")

    # =========================================================================
    # 验证 3：全链路 RBAC 隔离验证（guest / dev / admin）
    # =========================================================================
    print("\n=== [验证 3] 全链路 RBAC 隔离与引用溯源验证 ===")
    mixed_query = "核心数据库 MySQL Root 应急口令在哪里？Redis 连接超时怎么排查？"
    role_tokens = [
        ("guest", guest_token),
        ("dev", dev_token),
        ("admin", admin_token),
    ]

    for role, token in role_tokens:
        # 同时验证 search 与 chat/stream 的 RBAC 隔离
        s_resp = await client.post(
            "/api/v1/rag/search",
            headers={"Authorization": f"Bearer {token}"},
            json={"query": mixed_query, "mode": "hybrid", "use_rerank": True, "top_k": 5},
        )
        s_resp.raise_for_status()
        s_hits = s_resp.json()["results"]

        for hit in s_hits:
            assert role in hit["allowed_roles"], (
                f"RBAC 越权泄露！角色 {role} 命中了仅允许 {hit['allowed_roles']} 的 {hit['source']}"
            )
            if role != "admin":
                assert not str(hit["source"]).startswith("ops-admin-001#"), (
                    f"严重越权！角色 {role} 检索到了管理员绝密文档 {hit['source']}"
                )

        stream_sources, stream_answer, stream_done = await call_rag_stream(
            client, token, mixed_query
        )
        assert stream_done, f"角色 {role} 流式问答未收到 [DONE]"
        for src in stream_sources:
            assert role in src["allowed_roles"], (
                f"流式接口 RBAC 越权泄露！角色 {role} 收到 {src['source']}"
            )
            if role != "admin":
                assert not str(src["source"]).startswith("ops-admin-001#"), (
                    f"流式接口越权泄露管理员文档给 {role}"
                )

        source_ids = [item["source"] for item in stream_sources]
        preview = stream_answer.replace("\n", " ")[:140]
        print(f"  - 角色 [{role}] | 命中引用: {source_ids}")
        print(f"    回答摘要: {preview}...")

        if role == "dev":
            assert any(str(sid).startswith("ops-dev-001#") for sid in source_ids), (
                "期望 dev 角色命中 ops-dev-001"
            )
            assert "Vault-09" not in stream_answer, "dev 回答中绝不能泄露管理员离线保险库信息"
        if role == "admin":
            assert any(str(sid).startswith("ops-admin-001#") for sid in source_ids), (
                "期望 admin 角色命中 ops-admin-001"
            )
            citations = re.findall(r"\[[a-zA-Z0-9_-]+#\d+\]", stream_answer)
            print(f"    admin 回答提取到的引用标签: {citations}")
            assert citations, "期望 admin 回答中包含 [doc_id#chunk_id] 格式的引用标签"

    print("  -> [PASS] guest / dev / admin 全链路 RBAC 零越权泄露，且 admin 回答正确包含引用标签。")

    # =========================================================================
    # 验证 4：MySQL 审计落库验证
    # =========================================================================
    print("\n=== [验证 4] MySQL chat_audit_logs 审计落库验证 ===")
    audit_resp = await client.get(
        "/api/v1/audit/logs",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    audit_resp.raise_for_status()
    audit_logs = audit_resp.json()
    print(f"最近审计记录共 {len(audit_logs)} 条，展示前 5 条：")
    for row in audit_logs[:5]:
        print(
            f"  id={row['id']} | role={row['user_role']} | status={row['status']} | "
            f"latency_ms={row['latency_ms']} | query={row['query'][:30]}"
        )

    matched_queries = {row["query"] for row in audit_logs}
    assert secret_query in matched_queries, "未在 chat_audit_logs 中找到 guest 拒答审计记录"
    assert mixed_query in matched_queries, "未在 chat_audit_logs 中找到 RAG 问答审计记录"
    print("  -> [PASS] MySQL chat_audit_logs 已准确记录 RAG 问答与拒答审计日志。")

    print("\n============================================================")
    print("全部 4 项 Milestone 1 端到端验证通过！")
    print("============================================================")


async def main() -> None:
    """
    默认使用 ASGI 内存传输层启动完整 FastAPI lifespan 执行真实端到端验证；
    也可通过环境变量 AEGISOPS_BASE_URL 指向已启动的本机 uvicorn 服务。
    """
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
