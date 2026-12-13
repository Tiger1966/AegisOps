# 导入 asyncio 标准库，用于在独立脚本里驱动异步函数运行
import asyncio

# 导入 Embedding 异步客户端，用于脚本结束前优雅释放网络连接池
from app.rag.embedder import embedding_client

# 导入 Qdrant 异步客户端以及刚写的文档入库、权限检索函数
from app.rag.vector_store import qdrant_client, search_chunks, upsert_document

# 准备 3 篇不同安全密级的模拟运维文档，分别对应公开、研发、管理员绝密
DEMO_DOCS = [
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
]


async def main() -> None:
    """
    主测试流程：写入 3 篇不同权限文档，再以 guest / dev / admin 身份提出同一个敏感问题验证隔离效果。
    """
    try:
        print("=== 1. 开始写入 3 篇不同密级的模拟运维文档到 Qdrant ===")
        for doc in DEMO_DOCS:
            # 依次将每篇文档切分、向量化并打上 allowed_roles 标签写入 Qdrant
            count = await upsert_document(
                doc_id=doc["doc_id"],
                title=doc["title"],
                content=doc["content"],
                allowed_roles=doc["allowed_roles"],
            )
            print(f"已写入 {doc['doc_id']}（权限: {doc['allowed_roles']}），共 {count} 个切片")

        # 构造一个同时涉及管理员机密和研发手册的“越权试探”问题
        test_query = "核心数据库 MySQL Root 应急口令在哪里？Redis 连接超时怎么排查？"
        print(f"\n=== 2. 使用同一问题测试 3 级 RBAC 检索隔离 ===\n问题: {test_query}")

        # 依次模拟 guest、dev、admin 三种角色发起检索
        for role in ["guest", "dev", "admin"]:
            hits = await search_chunks(query=test_query, user_role=role, top_k=3)
            print(f"\n--- 当前查询角色: [{role}]，命中 {len(hits)} 条 ---")
            for item in hits:
                print(
                    f"  来源: [{item['source']}] | 相似度: {item['score']} | "
                    f"允许角色: {item['allowed_roles']} | 标题: {item['title']}"
                )
    finally:
        # 无论前面执行成功还是报错，退出前统一关闭两个异步 HTTP 连接池，避免资源泄漏警告
        await qdrant_client.close()
        await embedding_client.close()


# 只有直接运行该脚本时才执行 main()，被其他文件 import 时不会自动触发
if __name__ == "__main__":
    asyncio.run(main())
