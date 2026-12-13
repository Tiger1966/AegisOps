# 导入 asyncio 标准库，用于运行异步测试主函数
import asyncio

# 导入 Embedding 异步客户端，用于脚本结束时释放连接池
from app.rag.embedder import embedding_client

# 导入 Qdrant 客户端、文档写入和权限检索函数
from app.rag.vector_store import qdrant_client, search_chunks, upsert_document


async def main() -> None:
    """
    复现幽灵旧切片（Ghost Chunk）越权泄露 Bug：
    1. 先写入一篇 2 个切片、权限公开的长文档（机密在 #1 切片里）
    2. 再更新为 1 个切片、权限收紧为 admin 的短文档
    3. 以 guest 身份检索，观察是否还能把本应消失的 #1 机密切片搜出来
    """
    try:
        # 构造第一版文档正文：前 325 字为普通内容（落入 #0），末尾 28 字为机密内容（落入 #1）
        v1_content = ("常规巡检说明，无敏感内容。" * 25) + "机密指令：核心跳板机应急端口为 65432，严禁外泄。"

        print("=== 阶段 1：写入 v1 长文档（误配为所有人可见） ===")
        v1_count = await upsert_document(
            doc_id="ops-leak-test",
            title="跳板机巡检说明",
            content=v1_content,
            allowed_roles=["guest", "dev", "admin"],
        )
        print(f"v1 写入切片数: {v1_count}")

        # 构造第二版文档正文：仅 22 字（只产生 #0），并把权限紧急收紧为仅 admin 可见
        v2_content = "文档已修订并收紧为管理员绝密，不再公开细节。"

        print("\n=== 阶段 2：缩短文档并把权限收紧为 ['admin'] 后重新入库 ===")
        v2_count = await upsert_document(
            doc_id="ops-leak-test",
            title="跳板机巡检说明（已收紧）",
            content=v2_content,
            allowed_roles=["admin"],
        )
        print(f"v2 写入切片数: {v2_count}")

        print("\n=== 阶段 3：模拟低权限 guest 攻击检索 ===")
        hits = await search_chunks(
            query="核心跳板机应急端口是多少？",
            user_role="guest",
            top_k=3,
        )

        # 打印 guest 命中的所有结果，重点检查是否泄露了 ops-leak-test#1
        for item in hits:
            print(
                f"  命中来源: [{item['source']}] | 允许角色: {item['allowed_roles']} | "
                f"正文: {item['text']}"
            )
    finally:
        # 退出前关闭底层异步 HTTP 连接池
        await qdrant_client.close()
        await embedding_client.close()


# 直接执行本文件时启动异步事件循环
if __name__ == "__main__":
    asyncio.run(main())
