# 导入标准库：JSON 序列化、系统信息、进程编号、高精度计时器、字面量类型
import json
import os
import sys
import time
from typing import Literal

# 导入异步 HTTP 客户端与 Redis 异步客户端（纯网络协议探活，严禁执行任何 shell 命令）
import httpx
import redis.asyncio as redis

# 导入官方 Model Context Protocol Python SDK (mcp 2.x 将 FastMCP 更名为 MCPServer)
from mcp.server.mcpserver import MCPServer
from redis.exceptions import RedisError

# 导入 SQLAlchemy 文本查询构造器、异常基类与异步引擎工厂
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine

# 导入项目全局配置（仅读取连接地址与模型名，严禁向外输出任何密钥）
from app.core.config import settings

# 创建独立的 AegisOps 运维健康探活 MCP Server 实例
mcp = MCPServer("AegisOps-Ops-Health-MCP")


async def _probe_redis() -> dict[str, object]:
    """
    通过 Redis 协议异步探测连通性、内存占用与当前客户端连接数。
    """
    start = time.perf_counter()
    client = redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_connect_timeout=2.0,
        socket_timeout=2.0,
    )
    try:
        pong = await client.ping()
        memory_info = await client.info("memory")
        clients_info = await client.info("clients")
        server_info = await client.info("server")
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "service_name": "redis",
            "status": "healthy" if pong else "unhealthy",
            "latency_ms": latency_ms,
            "metrics": {
                "ping": bool(pong),
                "used_memory_human": str(memory_info.get("used_memory_human", "unknown")),
                "connected_clients": int(clients_info.get("connected_clients", 0)),
                "uptime_in_seconds": int(server_info.get("uptime_in_seconds", 0)),
            },
        }
    except (RedisError, OSError) as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "service_name": "redis",
            "status": "unhealthy",
            "latency_ms": latency_ms,
            "metrics": {"error": type(exc).__name__},
        }
    finally:
        await client.aclose()


async def _probe_qdrant() -> dict[str, object]:
    """
    通过 HTTP REST 接口异步探测 Qdrant 向量库集合状态与向量点数量。
    """
    start = time.perf_counter()
    collection_url = f"{settings.qdrant_url.rstrip('/')}/collections/{settings.qdrant_collection}"
    try:
        async with httpx.AsyncClient(timeout=3.0) as http_client:
            resp = await http_client.get(collection_url)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            resp.raise_for_status()
            body = resp.json()
            result = body.get("result", {}) if isinstance(body, dict) else {}
            return {
                "service_name": "qdrant",
                "status": "healthy" if result.get("status") == "green" else "degraded",
                "latency_ms": latency_ms,
                "metrics": {
                    "collection": settings.qdrant_collection,
                    "collection_status": str(result.get("status", "unknown")),
                    "points_count": int(result.get("points_count", 0) or 0),
                    "indexed_vectors_count": int(result.get("indexed_vectors_count", 0) or 0),
                },
            }
    except (httpx.HTTPError, ValueError, OSError) as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "service_name": "qdrant",
            "status": "unhealthy",
            "latency_ms": latency_ms,
            "metrics": {"error": type(exc).__name__},
        }


async def _probe_mysql() -> dict[str, object]:
    """
    通过 SQLAlchemy 异步连接池执行 SELECT 1 与审计表记录数探活。
    """
    start = time.perf_counter()
    engine = create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 3},
    )
    try:
        async with engine.connect() as conn:
            ping_val = await conn.scalar(text("SELECT 1"))
            try:
                audit_count = await conn.scalar(text("SELECT COUNT(*) FROM chat_audit_logs"))
            except SQLAlchemyError:
                audit_count = -1
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "service_name": "mysql",
            "status": "healthy" if ping_val == 1 else "unhealthy",
            "latency_ms": latency_ms,
            "metrics": {
                "select_1": int(ping_val or 0),
                "audit_log_rows": int(audit_count or 0),
            },
        }
    except (SQLAlchemyError, OSError) as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "service_name": "mysql",
            "status": "unhealthy",
            "latency_ms": latency_ms,
            "metrics": {"error": type(exc).__name__},
        }
    finally:
        await engine.dispose()


async def _probe_app() -> dict[str, object]:
    """
    检查 AegisOps 应用运行态与模型配置摘要（不包含任何密钥或敏感信息）。
    """
    start = time.perf_counter()
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return {
        "service_name": "app",
        "status": "healthy",
        "latency_ms": latency_ms,
        "metrics": {
            "python_version": sys.version.split()[0],
            "mcp_worker_pid": os.getpid(),
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "rerank_model": settings.rerank_model,
            "qdrant_collection": settings.qdrant_collection,
        },
    }


@mcp.tool()
async def inspect_service_health(
    service_name: Literal["mysql", "redis", "qdrant", "app"],
) -> str:
    """
    只读运维探活工具：异步检测 mysql / redis / qdrant / app 的连通性、响应延迟（ms）与关键运行指标。
    """
    if service_name == "redis":
        report = await _probe_redis()
    elif service_name == "qdrant":
        report = await _probe_qdrant()
    elif service_name == "mysql":
        report = await _probe_mysql()
    else:
        report = await _probe_app()
    return json.dumps(report, ensure_ascii=False)


if __name__ == "__main__":
    # 通过标准 stdio 传输协议启动 MCP Server（严禁向 stdout 打印非 JSON-RPC 杂项文本）
    mcp.run(transport="stdio")
