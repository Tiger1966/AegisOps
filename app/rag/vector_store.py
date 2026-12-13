# 导入标准库 uuid，用于生成确定性的向量点唯一主键（实现重复写入幂等）
import uuid

# 导入 Qdrant 官方异步客户端和数据模型定义
from qdrant_client import AsyncQdrantClient, models

# 导入项目全局配置（含 qdrant_url 和 qdrant_collection）
from app.core.config import settings

# 导入刚才验证通过的文本切分函数
from app.rag.chunker import chunk_text

# 导入 Step 2A 验证通过的云端异步向量化函数
from app.rag.embedder import embed_texts

# 常量：BAAI/bge-m3 模型输出的向量固定为 1024 维
VECTOR_SIZE = 1024

# 创建全局单例 Qdrant 异步客户端，复用底层 HTTP 连接池，设置 10 秒超时防止请求挂死
qdrant_client = AsyncQdrantClient(
    url=settings.qdrant_url,
    timeout=10,
)

async def ensure_collection() -> None:
    """
    检查 Qdrant 目标集合是否存在；不存在则创建集合，并确保 allowed_roles 与 doc_id 索引存在。
    """
    # 异步查询集合是否已创建
    exists = await qdrant_client.collection_exists(
        collection_name=settings.qdrant_collection
    )

    # 如果集合不存在，则先创建集合并指定 1024 维余弦相似度
    if not exists:
        await qdrant_client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

    # 为 allowed_roles 建立 KEYWORD 索引（Qdrant 建索引接口是幂等的，已存在会自动跳过）
    # 作用：检索时走索引执行 RBAC Pre-filtering
    await qdrant_client.create_payload_index(
        collection_name=settings.qdrant_collection,
        field_name="allowed_roles",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    # 为 doc_id 建立 KEYWORD 索引
    # 作用：按 doc_id 清理旧切片时直接走索引定位，避免全表扫描
    await qdrant_client.create_payload_index(
        collection_name=settings.qdrant_collection,
        field_name="doc_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


async def delete_document(doc_id: str) -> None:
    """
    按文档业务编号 doc_id 彻底删除该文档在 Qdrant 中的全部旧切片。
    参数 doc_id: 文档唯一业务编号，例如 "ops-leak-test"
    """
    # 调用 Qdrant 按条件删除接口，匹配 payload.doc_id 等于目标 doc_id 的所有向量点
    # wait=True 强制等待删除操作完全落盘后才返回，避免与随后的 upsert 发生并发乱序
    await qdrant_client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            )
        ),
        wait=True,
    )


async def upsert_document(
    doc_id: str,
    title: str,
    content: str,
    allowed_roles: list[str],
) -> int:
    """
    将单篇运维文档切分、向量化、清理旧切片并打上 RBAC 权限元数据后写入 Qdrant。
    参数 doc_id: 文档业务唯一编号
    参数 title: 文档标题
    参数 content: 文档正文
    参数 allowed_roles: 允许查看该文档的角色白名单
    返回值: 写入成功的切片数量
    """
    # 第一步：确保目标集合与两个 KEYWORD 索引均已就绪
    await ensure_collection()

    # 第二步：将长文本按 300 字窗口、50 字重叠切分为块
    chunks = chunk_text(content, chunk_size=300, chunk_overlap=50)
    if not chunks:
        return 0

    # 第三步：先批量调用云端 Embedding 接口生成全部新向量
    # 关键工程设计：必须在删旧数据之前算完新向量，防止外部 API 超时导致“旧数据已删、新数据未写”的丢数事故
    vectors = await embed_texts(chunks)

    # 第四步：在内存中组装全部新的 PointStruct 列表
    points: list[models.PointStruct] = []
    for idx, chunk in enumerate(chunks):
        # 基于 "doc_id#chunk_id" 生成确定性 UUID
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}#{idx}"))
        point = models.PointStruct(
            id=point_id,
            vector=vectors[idx],
            payload={
                "doc_id": doc_id,
                "chunk_id": idx,
                "title": title,
                "text": chunk,
                "allowed_roles": allowed_roles,
            },
        )
        points.append(point)

    # 第五步：新向量全部就绪后，同步清空该 doc_id 的所有历史旧切片，根除幽灵切片越权泄露
    await delete_document(doc_id)

    # 第六步：同步写入最新切片，wait=True 确保写入完成后再返回，保证紧接着查询即可见
    await qdrant_client.upsert(
        collection_name=settings.qdrant_collection,
        points=points,
        wait=True,
    )

    # 返回写入的切片总数
    return len(points)


async def search_chunks(
    query: str,
    user_role: str,
    top_k: int = 3,
) -> list[dict[str, object]]:
    """
    根据用户问题和真实角色执行带 RBAC 权限隔离的语义检索。
    参数 query: 用户自然语言提问
    参数 user_role: 服务端从 JWT 解析出的真实角色（如 "guest" / "dev" / "admin"）
    参数 top_k: 最多返回的相关切片数量
    返回值: 按相似度从高到低排序的字典列表
    """
    # 第一步：将用户提问转为 1024 维查询向量
    query_vectors = await embed_texts([query])
    query_vector = query_vectors[0]

    # 第二步：构造 Qdrant 底层过滤条件（Pre-filtering）
    # 含义：只允许命中 payload.allowed_roles 数组中包含 user_role 的向量点
    rbac_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="allowed_roles",
                match=models.MatchValue(value=user_role),
            )
        ]
    )

    # 第三步：调用 Qdrant 新版统一检索接口 query_points 执行带权限过滤的向量搜索
    response = await qdrant_client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        query_filter=rbac_filter,
        limit=top_k,
    )

    # 第四步：将 Qdrant 返回的结果整理为结构清晰的字典列表
    results: list[dict[str, object]] = []
    for point in response.points:
        # 防空兜底：若 payload 为 None 则回退为空字典，避免后续 .get() 报错
        payload = point.payload or {}
        results.append(
            {
                # 引用溯源标签，格式为 doc_id#chunk_id
                "source": f"{payload.get('doc_id')}#{payload.get('chunk_id')}",
                # 文档标题
                "title": payload.get("title", ""),
                # 余弦相似度得分，保留 4 位小数（越接近 1 语义越相关）
                "score": round(point.score, 4),
                # 该文档允许访问的角色列表（用于核验权限是否隔离成功）
                "allowed_roles": payload.get("allowed_roles", []),
                # 切片正文内容
                "text": payload.get("text", ""),
            }
        )

    # 返回最终检索结果
    return results
