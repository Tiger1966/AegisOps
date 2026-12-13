# 导入标准日志模块，用于在写库失败时记录异常详情
import logging

# 导入 MySQL 异步会话工厂
from app.db.mysql import AsyncSessionLocal

# 导入对话审计日志 ORM 模型
from app.models.audit import ChatAuditLog

# 定义审计仓储模块专属日志记录器
logger = logging.getLogger(__name__)


async def save_audit_log(
    user_role: str,
    query: str,
    answer: str,
    status: str,
    latency_ms: float,
) -> None:
    """
    将对话或 RAG 问答的审计记录异步写入 MySQL 的 chat_audit_logs 表。
    参数 user_role: 服务端 JWT 解析出的真实用户角色
    参数 query: 用户原始提问文本
    参数 answer: 模型生成的完整回答（入库时截取前 200 字符作为摘要）
    参数 status: 本次请求状态（如 success / refused / timeout / error）
    参数 latency_ms: 本次请求总耗时（毫秒）
    """
    # 从异步连接池借出一个数据库会话，退出 with 块时自动归还连接
    async with AsyncSessionLocal() as session:
        try:
            # 组装单条审计日志 ORM 实例
            log = ChatAuditLog(
                user_role=user_role,
                query=query,
                answer_preview=answer[:200],
                status=status,
                latency_ms=round(latency_ms, 2),
            )
            # 加入当前事务待提交队列
            session.add(log)
            # 异步提交事务落盘
            await session.commit()
        except Exception:
            # 写库失败必须显式回滚事务，保护连接池中的连接不被脏事务污染
            await session.rollback()
            # 记录服务端完整异常日志，不向外抛出以免影响主流程收尾
            logger.exception("审计日志写入 MySQL 失败（已回滚）")
