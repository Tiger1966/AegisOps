# 导入异步与标准库模块
import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

# 导入轻量中文分词库，用于在服务启动阶段预热词典，消除首次混合检索冷启动抖动
import jieba

# 导入 FastAPI 核心组件、流式响应、文件响应与静态资源挂载器
from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

# 导入 OpenAI 超时异常类
from openai import APITimeoutError

# 导入 Pydantic 模型定义工具
from pydantic import BaseModel, Field

# 导入 SQLAlchemy 异步查询构造器
from sqlalchemy import select

# 导入认证路由组、RAG 知识库路由组与排障 Agent 路由组
from app.api.agent import router as agent_router
from app.api.auth import router as auth_router
from app.api.rag import router as rag_router

# 导入全局配置、全局单例 LLM 客户端、JWT 鉴权与 RBAC 守卫
from app.core.config import settings
from app.core.llm import llm_client
from app.core.security import get_current_user, require_roles

# 导入独立的 MySQL 审计日志落库函数、数据库会话与 Redis 限流组件
from app.db.audit_repo import save_audit_log
from app.db.mysql import AsyncSessionLocal, Base, engine
from app.db.redis_client import check_rate_limit, redis_client

# 导入对话审计日志 ORM 模型
from app.models.audit import ChatAuditLog

# 导入云端 Embedding 异步客户端、Rerank 异步客户端以及 Qdrant 初始化函数与客户端
from app.rag.embedder import embedding_client
from app.rag.reranker import rerank_client
from app.rag.vector_store import ensure_collection, qdrant_client

# 定义主应用日志记录器
logger = logging.getLogger(__name__)

# 复用依赖注入声明
current_user_dependency = Depends(get_current_user)
admin_dependency = Depends(require_roles("admin"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 【服务启动时执行 1 次】验证 Redis 连通性
    await redis_client.ping()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)  # 创建 ORM 表结构（如果不存在）
    logger.info("Redis与MySQL连接池初始化成功")
    # 启动时确保 Qdrant 集合与 allowed_roles / doc_id 索引已初始化就绪
    await ensure_collection()
    # 在工作线程中预热 jieba 分词词典，消除首次混合检索约 380ms 的冷启动抖动
    await asyncio.to_thread(jieba.initialize)
    logger.info("Qdrant 集合初始化与 jieba 词典预热完成")
    yield  # <--- 分界线：服务正常运行期间停在这里接待请求

    # 【Ctrl+C / kill -15 优雅停机时执行 1 次】释放全部底层连接池，避免资源泄漏
    await redis_client.aclose()
    await llm_client.close()
    await engine.dispose()
    await qdrant_client.close()
    await embedding_client.close()
    await rerank_client.aclose()
    logger.info("已优雅关闭 Redis、MySQL、LLM、Qdrant、Embedding 与 Rerank 连接池")


app = FastAPI(title="AegisOps API", version="0.3.0", lifespan=lifespan)
app.include_router(auth_router)  # 注册 auth.py 的路由到主应用
app.include_router(rag_router)  # 将 RAG 知识库路由挂载到 FastAPI 主应用
app.include_router(agent_router)  # 将 LangGraph 排障 Agent 路由挂载到 FastAPI 主应用

# 挂载极简静态资源目录（零构建链单文件 Web UI）
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_web_ui() -> FileResponse:
    """
    返回 AegisOps 极简演示控制台首页。
    """
    return FileResponse(STATIC_DIR / "index.html")


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="用户提问")


@app.get("/health")
async def health_check():
    redis_ok = await redis_client.ping()
    return {"status": "ok", "redis": redis_ok}


async def real_llm_stream(req: ChatRequest, user_role: str):
    start = time.perf_counter()
    chunks: list[str] = []
    try:
        stream = await llm_client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": f"你是 AegisOps 研发运维排障助手。当前用户角色：{user_role}。回答要求简洁、准确、分点说明。",
                },
                {"role": "user", "content": req.query},
            ],
            stream=True,
        )

        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                chunks.append(delta)
                payload = json.dumps({"token": delta}, ensure_ascii=False)
                yield f"data: {payload}\n\n"

        yield "data: [DONE]\n\n"
        await save_audit_log(
            user_role,
            req.query,
            "".join(chunks),
            "success",
            (time.perf_counter() - start) * 1000,
        )

    except asyncio.CancelledError:
        logger.info("客户端主动断连，中止流式生成 | role=%s", user_role)
        raise
    except APITimeoutError:
        logger.error("LLM API 响应超时 | role=%s", user_role)
        await save_audit_log(
            user_role,
            req.query,
            "".join(chunks),
            "timeout",
            (time.perf_counter() - start) * 1000,
        )
        err_payload = json.dumps(
            {"error": "大模型响应超时，请稍后重试"}, ensure_ascii=False
        )
        yield f"event: error\ndata: {err_payload}\n\n"
    except Exception:
        logger.exception("LLM 流式调用未知异常")
        await save_audit_log(
            user_role,
            req.query,
            "".join(chunks),
            "error",
            (time.perf_counter() - start) * 1000,
        )
        err_payload = json.dumps(
            {"error": "模型服务暂时不可用，请稍后重试"}, ensure_ascii=False
        )
        yield f"event: error\ndata: {err_payload}\n\n"
    finally:
        logger.info("流式请求结束 | role=%s", user_role)


@app.post("/api/v1/chat/stream")
async def stream_chat(
    req: ChatRequest,
    current_user: dict = current_user_dependency,
):
    role = current_user["role"]  # 角色只信任服务端验签后的 JWT，绝不信前端传参
    await check_rate_limit(role, limit=5, window_sec=60)
    return StreamingResponse(
        real_llm_stream(req, role),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/v1/audit/logs")
async def list_audit_logs(
    current_user: dict = admin_dependency,
):
    async with AsyncSessionLocal() as session:
        stmt = select(ChatAuditLog).order_by(ChatAuditLog.id.desc()).limit(10)
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [
            {
                "id": r.id,
                "user_role": r.user_role,
                "query": r.query,
                "answer_preview": r.answer_preview,
                "status": r.status,
                "latency_ms": r.latency_ms,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
