# AegisOps — 企业级安全知识库与运维排障 Agent 平台

AegisOps 是一个面向企业内网安全与运维排障场景的全异步后端平台（Python 3.12 + FastAPI + Qdrant + LangGraph + MCP），重点解决企业落地 RAG 与 Agent 时的四个核心工程难题：**多角色检索权限隔离（RBAC）、无关召回与幻觉抑制、高危运维动作护栏与人工二次确认（HITL）、以及全链路可审计性**。

---

## 核心工程亮点

- **双路径 RBAC 隔离混合检索 + Rerank 阈值兜底**：
  - 向量检索（Qdrant `query_points`）与关键词检索（Qdrant `scroll` 全量分页 + `jieba` + `BM25Okapi`）共享同一个 Qdrant 底层 `allowed_roles` Pre-filtering，以 Qdrant 作为单一事实来源，彻底避免文档删改后 BM25 残留幽灵切片，且低权限角色零接触高权限语料。
  - RRF（Reciprocal Rank Fusion）融合两路召回，经硅基流动 `BAAI/bge-reranker-v2-m3` 精排与阈值（`0.25`）过滤；Rerank 上游异常时自动触发 **Fail-Open 降级**，不拖垮主问答链路。
  - 无高相关切片时在检索层直接触发确定性安全拒答（0 LLM Token 消耗），有命中时强制要求模型附带 `[doc_id#chunk_id]` 精确引用溯源。
- **LangGraph 排障 Agent + 官方 MCP 协议 + 三层安全护栏**：
  - 集成官方 `mcp` Python SDK（`MCPServer` + `stdio_client` + `ClientSession`），只读异步探测 `mysql` / `redis` / `qdrant` / `app` 连通性、延迟与运行指标，全程零 shell 调用。
  - `search_ops_knowledge` 工具严禁将 `user_role` 暴露给 LLM，由服务端运行态从验签 JWT 强制注入，杜绝模型越权传参。
  - 高危写操作（`restart_service` / `flush_cache`）强制经过 **命令注入扫描 + Pydantic 白名单 + RBAC 拦截 + Redis TTL=300s 审批挂起**；即使是 `admin` 也必须通过 `POST /api/v1/agent/approve/{approval_id}` 二次确认（Redis `GETDEL` 原子消费，二次重放返回 `409 Conflict`）。
- **生产级异步治理与零构建 Web UI**：
  - 全链路 `async/await`、显式外部超时控制、Redis Lua 原子限流（Fail-Open 降级）、MySQL 异步审计落库、防 CWE-209 客户端错误脱敏。
  - 附带单文件极简演示控制台（`static/index.html`）与生产级 Docker Compose + Nginx SSE 防缓冲反代方案。

---

## 系统架构图

```mermaid
flowchart LR
    User["浏览器 / Web UI / curl"] -->|"HTTP / SSE (8080 -> 80)"| Nginx["Nginx SSE 反代\nproxy_buffering off"]
    Nginx -->|"内网转发 :8000"| API["FastAPI 异步网关\nJWT 鉴权 + RBAC 守卫"]

    API -->|"Lua 原子限流 / HITL 审批单"| Redis[("Redis 7\n128MB LRU")]
    API -->|"异步审计落库"| MySQL[("MySQL 8.0\nchat_audit_logs")]

    API --> RAG["RAG 检索引擎\nHybrid(Vector + BM25) + RRF"]
    RAG -->|"allowed_roles Pre-filtering"| Qdrant[("Qdrant 向量库\n1024维 COSINE")]
    RAG -->|"精排 + 0.25 阈值过滤"| Rerank["硅基流动 Rerank\nbge-reranker-v2-m3"]

    API --> Agent["LangGraph 状态机\nPlanner -> Guardrails -> Finalize"]
    Agent -->|"服务端注入 user_role"| RAG
    Agent -->|"stdio MCP 协议"| MCP["Ops Health MCP Server\nMySQL/Redis/Qdrant/App 探活"]
    Agent -->|"命令注入/白名单/RBAC/HITL"| Guard["安全护栏层"]
    Agent -->|"Function Calling / SSE"| LLM["DeepSeek LLM"]
    RAG -->|"temperature=0.1 SSE"| LLM
```

---

## RAG 自动化量化评测（Baseline vs Optimized）

基于 [eval/corpus.json](eval/corpus.json)（18 篇三级权限企业运维文档）与 [eval/dataset.json](eval/dataset.json)（35 题：精确错误码 10 题、语义改写 12 题、跨角色越权试探 8 题、知识库外无关题 5 题），通过 [scripts/run_eval.py](scripts/run_eval.py) 执行真实端到端评测（DeepSeek `temperature=0.0` + Pydantic 校验作为 LLM-as-a-Judge）：

| 评测指标 | Config A: Baseline (纯向量 Top-5) | Config B: Optimized (混合+Rerank+阈值) | 变化幅度 (B - A) |
| :--- | :---: | :---: | :---: |
| **Recall@5**（可答题召回率） | 100.00% | 100.00% | 0.00% |
| **MRR@5**（首条精准排序） | 0.9773 | 0.9773 | 0.0000 |
| ↳ 精确错误码 MRR@5（10题） | 0.9500 | 0.9500 | 0.0000 |
| ↳ 语义改写题 MRR@5（12题） | 1.0000 | 1.0000 | 0.0000 |
| **RBAC 越权泄露率** | 0.00% (0条) | 0.00% (0条) | 0.00% |
| **拒答准确率**（越权+无关 13题） | 61.54% | 100.00% | +38.46% |
| ↳ 检索层阈值硬拦截率（0 LLM成本） | 0.00% | 100.00% | +100.00% |
| **幻觉率**（LLM-as-a-Judge） | 0.00% (0/35) | 0.00% (0/35) | 0.00% |
| **引用标注有效率**（`[doc_id#chunk_id]`） | 100.00% | 100.00% | 0.00% |
| **检索延迟 P50** | 211.72 ms | 513.24 ms | +301.52 ms |
| **检索延迟 P95** | 312.56 ms | 632.56 ms | +320.00 ms |

> 完整评测明细见 [eval/report.md](eval/report.md)。虽然云端 Rerank 带来约 300ms 检索 RTT，但 13 道越权/无关题在检索层直接短路拒答（0 无效 Token），35 题端到端总耗时反而从 **45.45s 降至 24.68s（提速 45.7%）**。

---

## 真实生产级排障与安全攻防复盘

### 案例 1：FastAPI `async def` 事件循环阻塞与 SSE 半路断连 `curl (18)`
- **现象**：压测 5 并发请求时接口响应从 2s 线性飙升至 `10.02s`；上游流式调用中途异常时，客户端直接抛出 `curl: (18) transfer closed with outstanding read data remaining` 导致连接异常中断。
- **根因**：在 `async def` 路由中混入同步阻塞调用会卡死单线程事件循环；流式生成器未捕获 `APITimeoutError` / `Exception` / `asyncio.CancelledError` 会直接撕裂 HTTP chunked 响应流。
- **修复**：全链路改用 `AsyncOpenAI`、`httpx.AsyncClient`、`redis.asyncio` 与 `asyncio.to_thread`（承载 `jieba` 分词与 `BM25` 计算）；在流式生成器内显式捕获异常并推送脱敏 `event: error`，正常结束发送 `data: [DONE]\n\n` 并在 `lifespan` 阶段优雅关闭所有连接池。

### 案例 2：Redis 宕机引发 28s+ 雪崩卡死与 `TTL=-1` 永久封禁
- **现象**：模拟 Redis 容器停止后，对话接口 hang 住超过 28 秒才报错；早期分步执行 `INCR` + `EXPIRE` 在并发异常下可能遗留无过期时间的限流 Key（`TTL=-1`），导致角色被永久 429 封禁。
- **根因**：默认客户端未配短超时导致 TCP 重试拖垮主业务；非原子两步命令存在竞态窗口。
- **修复**：`redis_client` 强制配置 `socket_connect_timeout=1.0`、`socket_timeout=1.0`，并将限流逻辑封装为单条原子 Lua 脚本（`INCR` + 首次 `EXPIRE`）；针对旁路限流捕获 `RedisError` 触发 **Fail-Open 降级放行**（对比：鉴权与 RBAC 保持 **Fail-Closed 故障拒绝**）。

### 案例 3：RAG 文档缩短更新导致幽灵旧切片（Ghost Chunk）越权泄露
- **现象**：管理员将一篇长文档更新为更短版本并收紧 `allowed_roles` 后，直接按 `doc_id#idx` 覆盖写入只会覆盖 `chunk 0`，残留的 `chunk 1/2` 仍带有旧权限标签，导致低权限用户仍能搜出旧机密内容。
- **根因**：增量幂等 `upsert` 不会自动清理多余的历史分片；若改为先删后算向量，外部 Embedding API 超时又会引发“旧数据已删、新数据未写”的丢数事故。
- **修复**：在 [app/rag/vector_store.py](app/rag/vector_store.py) 固化严格顺序：**先 `embed_texts` 全部成功 → 再 `delete_document(..., wait=True)` 清空该 `doc_id` 全部旧切片 → 最后 `upsert(..., wait=True)` 同步落盘**，并为 `allowed_roles` 与 `doc_id` 建立 Qdrant `KEYWORD` 索引。

---

## 快速启动（本地开发）

```bash
# 1. 准备环境变量（填入 DeepSeek 与硅基流动 API Key，严禁提交 .env）
cp .env.example .env

# 2. 启动本地基础依赖（MySQL / Redis / Qdrant）
docker compose up -d

# 3. 同步依赖并启动 FastAPI（自动预热 jieba 并初始化 Qdrant 索引）
uv sync
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# 4. 打开极简 Web UI 控制台
# 浏览器访问: http://127.0.0.1:8000/
```

运行自动化验证与评测脚本：
```bash
uv run python scripts/verify_milestone1.py          # RAG 混合检索 + Rerank + RBAC + 审计
PYTHONPATH=. uv run python scripts/run_eval.py      # 35 题 Baseline vs Optimized 量化评测
uv run python scripts/verify_milestone3.py          # LangGraph Agent + MCP + 护栏 + HITL 审批
```

---

## 生产部署（2C2G / 2C4G 轻量云服务器一键启动）

生产编排文件 [docker-compose.prod.yml](docker-compose.prod.yml) 仅通过 Nginx 暴露单一入口端口，内部私有网络隔离 MySQL（`innodb_buffer_pool_size=128M`）、Redis（`maxmemory 128mb allkeys-lru`）、Qdrant 与非 root 用户运行的单 Worker Uvicorn。

```bash
# 1. 配置 .env 后一键构建并启动 5 容器全栈（本地默认 8080，云服务器可设 APP_PORT=80）
APP_PORT=8080 docker compose -f docker-compose.prod.yml up -d --build

# 2. 查看 5 容器健康状态（确认全部为 Up (healthy)）
docker compose -f docker-compose.prod.yml ps

# 3. 首次启动后向生产库灌入示例运维文档（可选）
docker compose -f docker-compose.prod.yml exec app python -c "
import asyncio, json
from app.rag.vector_store import upsert_document, qdrant_client
from app.rag.embedder import embedding_client
async def seed():
    try:
        for d in json.load(open('eval/corpus.json')):
            await upsert_document(d['doc_id'], d['title'], d['content'], d['allowed_roles'])
        print('Seed done')
    finally:
        await qdrant_client.close()
        await embedding_client.close()
asyncio.run(seed())
"
```

---

## 线上排障常用 Linux 命令清单

```bash
# 查看应用与 Nginx 实时日志
docker compose -f docker-compose.prod.yml logs -f --tail=100 app nginx

# 检查宿主机监听端口（确认仅 80/8080 对外暴露，3306/6379/6333/8000 未暴露公网）
ss -tlnp

# 监控轻量云服务器内存、Swap 与磁盘空间（防 OOM 与容器日志撑爆磁盘）
free -h && df -h && docker stats --no-stream

# 使用 curl -N 验证 Nginx 反代下 SSE 是否逐字实时推送（无缓冲卡顿）
TOKEN=$(curl -s -X POST http://127.0.0.1:8080/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}' | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

curl -N -X POST http://127.0.0.1:8080/api/v1/rag/chat/stream \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"核心数据库 MySQL Root 应急口令在哪里？"}'
```
