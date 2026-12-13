# 导入标准日志模块，用于服务端记录检索接口异常堆栈
import logging

# 导入 Literal 类型，用于把允许的角色严格限制在固定白名单内
from typing import Literal

# 导入路由分组器 APIRouter、依赖注入工具 Depends 与标准化 HTTP 异常
from fastapi import APIRouter, Depends, HTTPException

# 导入流式响应类，用于 SSE 推送 RAG 引用来源与回答 Token
from fastapi.responses import StreamingResponse

# 导入 Pydantic 模型基类和字段校验器 Field
from pydantic import BaseModel, Field

# 导入第 1 周实现的 JWT 身份解析与 RBAC 权限守卫闭包（越权自动拦截返 403，未登录返 401）
from app.core.security import get_current_user, require_roles

# 导入 Redis 滑动窗口限流函数
from app.db.redis_client import check_rate_limit

# 导入检索模式字面量类型
from app.rag.hybrid_retriever import RetrievalMode

# 导入 RAG 检索与流式问答核心编排函数
from app.rag.qa import rag_chat_stream, search_knowledge_base

# 导入 Day 6 实现的 Qdrant 异步删文档、写文档函数
from app.rag.vector_store import delete_document, upsert_document

# 定义 RAG 路由模块专属日志记录器
logger = logging.getLogger(__name__)

# 定义合法角色字面量类型：客户端只能传这 3 个值，传其他任意字符串都会被 FastAPI 拦截返 422
RoleType = Literal["guest", "dev", "admin"]

# 创建 RAG 专属路由组，所有接口统一挂载在 /api/v1/rag 路径前缀下
router = APIRouter(prefix="/api/v1/rag", tags=["RAG 知识库"])

# 复用依赖实例，保持接口签名整洁
current_user_dependency = Depends(get_current_user)
admin_dependency = Depends(require_roles("admin"))


class DocumentUpsertRequest(BaseModel):
    """
    知识库文档新增/更新接口的请求体模型（Pydantic 自动做类型与长度校验）。
    """

    # 文档唯一业务编号，必填，长度限制在 1~64 字符之间
    doc_id: str = Field(..., min_length=1, max_length=64)
    # 文档标题，必填，长度限制在 1~200 字符之间
    title: str = Field(..., min_length=1, max_length=200)
    # 文档正文内容，必填，最大允许 50000 字符，防止超大报文打爆内存和 Embedding 额度
    content: str = Field(..., min_length=1, max_length=50000)
    # 允许查看该文档的角色白名单，必填且至少包含 1 个合法角色
    allowed_roles: list[RoleType] = Field(..., min_length=1)


class RagSearchRequest(BaseModel):
    """
    知识库检索调试与评测接口的请求体模型。
    注意：严禁在请求体中接收 user_role，角色只从服务端验签后的 JWT 获取。
    """

    # 用户查询文本
    query: str = Field(..., min_length=1, max_length=500, description="检索问题")
    # 最终返回的切片条数
    top_k: int = Field(default=3, ge=1, le=20, description="最终返回条数")
    # 粗排阶段每路召回的候选切片数量
    candidate_k: int = Field(default=10, ge=1, le=50, description="粗排候选条数")
    # 检索模式：vector（纯向量）或 hybrid（向量 + BM25 + RRF 融合）
    mode: RetrievalMode = Field(default="hybrid", description="检索模式")
    # 是否启用硅基流动 Rerank 精排与相关性阈值兜底
    use_rerank: bool = Field(default=True, description="是否开启 Rerank 精排")


class RagChatRequest(BaseModel):
    """
    RAG 流式问答接口的请求体模型。
    """

    # 用户提问文本
    query: str = Field(..., min_length=1, max_length=500, description="用户提问")
    # 精排后喂给大模型的参考切片条数
    top_k: int = Field(default=3, ge=1, le=10, description="参考切片条数")
    # 粗排阶段每路召回的候选切片数量
    candidate_k: int = Field(default=10, ge=1, le=50, description="粗排候选条数")
    # 检索模式，默认启用混合检索
    mode: RetrievalMode = Field(default="hybrid", description="检索模式")
    # 是否启用 Rerank 精排，默认开启
    use_rerank: bool = Field(default=True, description="是否开启 Rerank 精排")


@router.post("/documents")
async def create_or_update_document(
    req: DocumentUpsertRequest,
    # 强制权限守卫：仅允许 JWT 角色为 admin 的用户写入或更新知识库，防止 RAG 投毒攻击
    _admin: dict = admin_dependency,
) -> dict[str, object]:
    """
    管理员写入或更新单篇运维文档（内部自动执行：切分 → 向量化 → 同步删旧切片 → 同步写新切片）。
    """
    # 使用 set 对角色列表去重后再转回 list，避免客户端重复传 ["admin", "admin"] 产生冗余元数据
    # 显式声明为普通字符串列表 list[str]，并遍历去重后的角色白名单逐个放入
    # 作用：既完成去重，又彻底消除静态类型检查器对 list[Literal] 不可直接赋给 list[str] 的红线报错
    unique_roles: list[str] = []
    for role in set(req.allowed_roles):
        unique_roles.append(str(role))

    # 异步执行文档入库，获取最终写入 Qdrant 的切片数量
    chunks_written = await upsert_document(
        doc_id=req.doc_id,
        title=req.title,
        content=req.content,
        allowed_roles=unique_roles,
    )

    # 返回标准化 JSON 响应
    return {
        "status": "ok",
        "doc_id": req.doc_id,
        "allowed_roles": unique_roles,
        "chunks_written": chunks_written,
    }


@router.delete("/documents/{doc_id}")
async def remove_document(
    doc_id: str,
    # 强制权限守卫：仅允许 admin 删除知识库文档
    _admin: dict = admin_dependency,
) -> dict[str, str]:
    """
    管理员按 doc_id 彻底删除该文档在 Qdrant 中的全部切片。
    """
    # 调用同步等待落盘的删除函数，确保删除完成后才返回成功响应
    await delete_document(doc_id)

    # 返回删除确认信息
    return {
        "status": "deleted",
        "doc_id": doc_id,
    }


@router.post("/search")
async def search_rag_documents(
    req: RagSearchRequest,
    # 强制登录校验：角色仅来自验签后的 JWT
    current_user: dict = current_user_dependency,
) -> dict[str, object]:
    """
    执行带 RBAC 权限隔离的知识库检索（支持纯向量 / 混合+RRF 切换与 Rerank 开关），
    便于排查召回质量以及后续 Milestone 2 量化对比评测。
    """
    role = str(current_user["role"])
    try:
        hits = await search_knowledge_base(
            query=req.query,
            user_role=role,
            top_k=req.top_k,
            candidate_k=req.candidate_k,
            mode=req.mode,
            use_rerank=req.use_rerank,
        )
    except Exception as exc:
        # 服务端记录完整异常堆栈，向客户端返回脱敏错误（防 CWE-209）
        logger.exception("知识库检索接口异常 | role=%s", role)
        raise HTTPException(
            status_code=503,
            detail="知识库检索服务暂时不可用，请稍后重试",
        ) from exc

    return {
        "query": req.query,
        "role": role,
        "mode": req.mode,
        "use_rerank": req.use_rerank,
        "total": len(hits),
        "results": hits,
    }


@router.post("/chat/stream")
async def stream_rag_chat(
    req: RagChatRequest,
    # 强制登录校验：角色仅来自验签后的 JWT
    current_user: dict = current_user_dependency,
) -> StreamingResponse:
    """
    带 RBAC 隔离、混合检索、Rerank 阈值兜底与引用溯源的 RAG 流式问答接口（SSE）。
    """
    role = str(current_user["role"])
    # 复用现有 Redis 限流策略：同一角色 60 秒内最多 5 次流式问答
    await check_rate_limit(role, limit=5, window_sec=60)

    return StreamingResponse(
        rag_chat_stream(
            query=req.query,
            user_role=role,
            top_k=req.top_k,
            candidate_k=req.candidate_k,
            mode=req.mode,
            use_rerank=req.use_rerank,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
