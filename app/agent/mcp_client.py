# 导入标准库：异步超时控制、JSON 解析、日志、环境变量、路径、当前 Python 解释器路径
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Literal

# 导入官方 MCP Python SDK 客户端与 stdio 传输层
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# 定义 MCP 客户端模块日志记录器
logger = logging.getLogger(__name__)

# 允许探测的服务名称白名单
ServiceName = Literal["mysql", "redis", "qdrant", "app"]

# 定位项目根目录，保证子进程无论从哪个工作目录启动都能找到 app.mcp_server.ops_mcp
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


async def _invoke_mcp_tool(service_name: ServiceName) -> dict[str, object]:
    """
    通过官方 MCP stdio 协议拉起独立 MCP Server 子进程并调用 inspect_service_health 工具。
    """
    # 构造子进程环境变量，确保 PYTHONPATH 指向项目根目录（适配本地与 Docker 环境）
    child_env = os.environ.copy()
    existing_pythonpath = child_env.get("PYTHONPATH", "")
    root_str = str(PROJECT_ROOT)
    if root_str not in existing_pythonpath.split(os.pathsep):
        child_env["PYTHONPATH"] = (
            f"{root_str}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else root_str
        )

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server.ops_mcp"],
        env=child_env,
        cwd=root_str,
    )

    # 通过官方 MCP ClientSession 完成握手（initialize）与工具调用（call_tool）
    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        result = await session.call_tool(
            "inspect_service_health",
            arguments={"service_name": service_name},
        )

        # 提取 MCP 返回的文本内容块并解析为 JSON 字典
        for item in result.content:
            text_val = getattr(item, "text", None)
            if isinstance(text_val, str) and text_val.strip():
                parsed = json.loads(text_val)
                if isinstance(parsed, dict):
                    return parsed

        return {
            "service_name": service_name,
            "status": "unknown",
            "latency_ms": 0.0,
            "metrics": {"detail": "MCP 工具未返回有效内容"},
        }


async def call_mcp_health_check(
    service_name: ServiceName,
    timeout_sec: float = 10.0,
) -> dict[str, object]:
    """
    带超时保护（默认 10s）与异常容错的 MCP 服务健康检查入口。
    参数 service_name: 目标服务名称（mysql / redis / qdrant / app）
    参数 timeout_sec: MCP 调用总超时时间（秒）
    返回值: 包含 status、latency_ms、metrics 的结构化探活结果
    """
    try:
        return await asyncio.wait_for(
            _invoke_mcp_tool(service_name),
            timeout=timeout_sec,
        )
    except TimeoutError:
        logger.error("MCP 健康探活超时 | service=%s | timeout=%ss", service_name, timeout_sec)
        return {
            "service_name": service_name,
            "status": "timeout",
            "latency_ms": round(timeout_sec * 1000.0, 2),
            "metrics": {"error": "MCP 服务探活超时，请稍后重试"},
        }
    except Exception:
        # 服务端记录完整堆栈，对调用方与大模型返回脱敏摘要（防 CWE-209）
        logger.exception("MCP 健康探活调用异常 | service=%s", service_name)
        return {
            "service_name": service_name,
            "status": "error",
            "latency_ms": 0.0,
            "metrics": {"error": "MCP 探活通道暂时不可用"},
        }
