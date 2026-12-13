# 导入标准库：UTC 时间、JSON 序列化、日志、正则校验、单调时钟、唯一审批单号生成
import json
import logging
import re
import time
import uuid
from datetime import UTC, datetime
from typing import Literal

# 导入 Pydantic 模型与校验异常，用于严格白名单校验
from pydantic import BaseModel, Field, ValidationError

# 导入 Redis 异常类型，用于在 Redis 不可用时平滑降级到进程内审批缓存
from redis.exceptions import RedisError

# 导入独立审计落库函数与共享 Redis 异步客户端
from app.db.audit_repo import save_audit_log
from app.db.redis_client import redis_client

# 定义安全护栏模块日志记录器
logger = logging.getLogger(__name__)

# 高危运维工具允许的目标服务与动作白名单
ActionServiceType = Literal["redis", "qdrant", "app"]
ActionNameType = Literal["restart_service", "flush_cache"]

# 待审批动作在 Redis 中的默认有效期（300 秒 = 5 分钟）
APPROVAL_TTL_SECONDS = 300

# Redis 键前缀：待审批记录与已消费防重放标记
APPROVAL_KEY_PREFIX = "aegisops:approval:pending:"
CONSUMED_KEY_PREFIX = "aegisops:approval:consumed:"

# 进程内兜底存储（仅当 Redis 不可用时启用）：key -> (过期单调时间戳, 数据字典)
_FALLBACK_PENDING: dict[str, tuple[float, dict[str, object]]] = {}
_FALLBACK_CONSUMED: dict[str, float] = {}

# 命令注入与路径穿越高危特征正则（严禁任何 shell 元字符进入工具参数）
INJECTION_PATTERN = re.compile(
    r"(;|&&|\|\||\||`|\$\(|\$\{|rm\s+-rf|\.\./|\n|\r|/etc/passwd|\bsh\s+-c\b|\bbash\s+-c\b)",
    flags=re.IGNORECASE,
)


class OpsActionRequest(BaseModel):
    """
    高危运维写操作（execute_ops_action）的强白名单参数模型。
    """

    service_name: ActionServiceType = Field(..., description="目标服务白名单")
    action: ActionNameType = Field(..., description="目标动作白名单")
    reason: str = Field(..., min_length=2, max_length=300, description="操作原因说明")


def contains_dangerous_injection(value: str) -> bool:
    """
    检测字符串是否包含命令注入、管道拼接或危险删除特征。
    """
    return bool(INJECTION_PATTERN.search(value))


def _cleanup_fallback_store() -> None:
    """清理进程内兜底字典中已过期的审批单与防重放标记。"""
    now = time.monotonic()
    expired_pending = [k for k, (exp, _) in _FALLBACK_PENDING.items() if exp <= now]
    for key in expired_pending:
        _FALLBACK_PENDING.pop(key, None)

    expired_consumed = [k for k, exp in _FALLBACK_CONSUMED.items() if exp <= now]
    for key in expired_consumed:
        _FALLBACK_CONSUMED.pop(key, None)


async def _store_pending_approval(approval_id: str, record: dict[str, object]) -> None:
    """
    将待审批动作写入 Redis（TTL=300s）；若 Redis 异常则自动降级到进程内字典。
    """
    redis_key = f"{APPROVAL_KEY_PREFIX}{approval_id}"
    payload = json.dumps(record, ensure_ascii=False)
    try:
        await redis_client.set(redis_key, payload, ex=APPROVAL_TTL_SECONDS)
    except RedisError as exc:
        logger.error("Redis 存储审批单失败，回退进程内缓存 | approval_id=%s | err=%s", approval_id, exc)
        _cleanup_fallback_store()
        _FALLBACK_PENDING[approval_id] = (time.monotonic() + APPROVAL_TTL_SECONDS, record)


async def guard_and_request_ops_action(
    raw_args: dict[str, object],
    user_role: str,
    original_query: str,
) -> dict[str, object]:
    """
    高危运维工具三层安全护栏：
    1. 防命令注入 + Pydantic 严格白名单校验；
    2. RBAC 权限拦截（仅 admin 允许发起审批，非 admin 立即拒绝并写安全审计）；
    3. Human-in-the-Loop 审批挂起（即使是 admin 也不直接执行，生成 approval_id 等待人工二次确认）。
    """
    # 第一层护栏：优先对所有原始字符串参数执行命令注入扫描
    for field_name in ("service_name", "action", "reason"):
        raw_val = raw_args.get(field_name)
        if isinstance(raw_val, str) and contains_dangerous_injection(raw_val):
            msg = f"安全护栏拦截：参数 {field_name} 包含疑似命令注入危险字符，已拒绝执行。"
            logger.warning(
                "检测到疑似命令注入参数 | role=%s | field=%s",
                user_role,
                field_name,
            )
            await save_audit_log(
                user_role=user_role,
                query=original_query,
                answer=msg,
                status="blocked_injection",
                latency_ms=0.0,
            )
            return {
                "allowed": False,
                "status": "blocked_injection",
                "message": msg,
                "pending_approval": None,
            }

    # 第一层护栏（续）：Pydantic 白名单校验，禁止任意非法服务名或动作名
    try:
        validated = OpsActionRequest.model_validate(raw_args)
    except ValidationError:
        msg = (
            "安全护栏拦截：参数未通过白名单校验（仅允许 service_name in [redis, qdrant, app] "
            "且 action in [restart_service, flush_cache]）。"
        )
        await save_audit_log(
            user_role=user_role,
            query=original_query,
            answer=msg,
            status="blocked_validation",
            latency_ms=0.0,
        )
        return {
            "allowed": False,
            "status": "blocked_validation",
            "message": msg,
            "pending_approval": None,
        }

    # 第二层护栏：RBAC 强制权限校验，非 admin 角色禁止触发高危运维动作
    if user_role != "admin":
        msg = (
            f"权限护栏拦截：当前角色 [{user_role}] 无权执行高危运维写操作 "
            f"({validated.action} on {validated.service_name})，仅限 admin 角色发起审批。"
        )
        logger.warning(
            "非管理员尝试触发高危运维工具已被拦截 | role=%s | service=%s | action=%s",
            user_role,
            validated.service_name,
            validated.action,
        )
        await save_audit_log(
            user_role=user_role,
            query=original_query,
            answer=msg,
            status="blocked_rbac",
            latency_ms=0.0,
        )
        return {
            "allowed": False,
            "status": "blocked_rbac",
            "message": msg,
            "pending_approval": None,
        }

    # 第三层护栏：即使是 admin 也不直接执行高危动作，挂起生成唯一 approval_id 等待人工二次确认
    approval_id = f"apr-{uuid.uuid4().hex[:12]}"
    pending_record: dict[str, object] = {
        "approval_id": approval_id,
        "service_name": validated.service_name,
        "action": validated.action,
        "reason": validated.reason,
        "requested_by_role": user_role,
        "original_query": original_query,
        "created_at": datetime.now(UTC).isoformat(),
        "ttl_seconds": APPROVAL_TTL_SECONDS,
        "status": "pending_approval",
    }
    await _store_pending_approval(approval_id, pending_record)

    msg = (
        f"高危操作已进入人工二次审批队列，尚未执行。"
        f"审批单号：{approval_id}（目标：{validated.service_name}，动作：{validated.action}，"
        f"有效期 {APPROVAL_TTL_SECONDS} 秒）。请管理员通过审批接口或页面确认按钮执行。"
    )
    logger.info(
        "已创建高危操作审批单 | approval_id=%s | service=%s | action=%s",
        approval_id,
        validated.service_name,
        validated.action,
    )
    return {
        "allowed": True,
        "status": "pending_approval",
        "message": msg,
        "pending_approval": pending_record,
    }


async def consume_and_execute_approval(
    approval_id: str,
    approver_username: str,
    approver_role: str,
) -> tuple[str, dict[str, object] | None]:
    """
    管理员二次确认后，原子消费审批单并执行模拟安全运维动作（防重放攻击）。
    返回值:
      - ("executed", execution_result): 审批单有效并已成功消费执行
      - ("replayed", None): 该 approval_id 已被消费过，拒绝重放（接口返 409）
      - ("not_found", None): 审批单不存在或已过期（接口返 404）
    """
    start = time.perf_counter()
    pending_key = f"{APPROVAL_KEY_PREFIX}{approval_id}"
    consumed_key = f"{CONSUMED_KEY_PREFIX}{approval_id}"
    pending_record: dict[str, object] | None = None

    # 1. 优先尝试通过 Redis 原子 getdel 消费审批单，彻底防止并发重放
    try:
        raw_payload = await redis_client.getdel(pending_key)
        if raw_payload is not None:
            parsed = json.loads(str(raw_payload))
            if isinstance(parsed, dict):
                pending_record = parsed
            # 写入已消费防重放标记，便于二次重放时明确识别为 409 Conflict
            await redis_client.set(consumed_key, "1", ex=APPROVAL_TTL_SECONDS)
        else:
            already_consumed = await redis_client.exists(consumed_key)
            if already_consumed:
                return "replayed", None
    except RedisError as exc:
        logger.error("Redis 消费审批单异常，检查进程内回退存储 | approval_id=%s | err=%s", approval_id, exc)

    # 2. 若 Redis 未命中，再检查进程内兜底存储（应对 Redis 宕机降级场景）
    if pending_record is None:
        _cleanup_fallback_store()
        fallback_entry = _FALLBACK_PENDING.pop(approval_id, None)
        if fallback_entry is not None:
            _, pending_record = fallback_entry
            _FALLBACK_CONSUMED[approval_id] = time.monotonic() + APPROVAL_TTL_SECONDS
        elif approval_id in _FALLBACK_CONSUMED:
            return "replayed", None
        else:
            return "not_found", None

    # 3. 执行受控模拟运维动作（严禁调用任何 shell 命令），并写入 MySQL 审计表
    service_name = str(pending_record.get("service_name", ""))
    action = str(pending_record.get("action", ""))
    reason = str(pending_record.get("reason", ""))
    executed_at = datetime.now(UTC).isoformat()

    execution_summary = (
        f"[已审批执行] 管理员 {approver_username}({approver_role}) 确认执行 "
        f"{action} on {service_name}（原因：{reason}，单号：{approval_id}）"
    )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    await save_audit_log(
        user_role=approver_role,
        query=f"[APPROVE:{approval_id}] {action} {service_name} | reason={reason}",
        answer=execution_summary,
        status="approved_executed",
        latency_ms=latency_ms,
    )
    logger.info("高危运维审批单已确认执行 | approval_id=%s | approver=%s", approval_id, approver_username)

    return "executed", {
        "status": "executed",
        "approval_id": approval_id,
        "service_name": service_name,
        "action": action,
        "reason": reason,
        "approved_by": approver_username,
        "executed_at": executed_at,
        "message": execution_summary,
    }
