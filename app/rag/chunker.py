def chunk_text(text: str, chunk_size: int = 300, chunk_overlap: int = 50) -> list[str]:
    """
    将长文本按固定窗口大小与重叠长度切分为多个小块（Chunk）。
    参数 text: 原始文档字符串
    参数 chunk_size: 单个切片的最大字符数，默认 300
    参数 chunk_overlap: 相邻两块的重叠字符数，默认 50，防止关键句子在边界被截断
    返回值: 切分后的非空字符串列表
    """
    # 参数校验：窗口大小必须为正整数
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    # 参数校验：重叠长度不能为负，且必须严格小于窗口大小，否则每次前进的步长 <= 0 会死循环
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")

    # 去掉首尾多余的空格和换行符
    cleaned = text.strip()

    # 空文本直接返回空列表
    if not cleaned:
        return []

    # 存放切分后的文本块列表
    chunks: list[str] = []
    # 当前窗口的起始字符下标
    start = 0
    # 每次窗口向右移动的步长（窗口大小减去重叠部分）
    step = chunk_size - chunk_overlap

    # 只要起点还没越过文本总长度，就继续向后切
    while start < len(cleaned):
        # 计算本次窗口的结束下标（Python 切片超出长度会自动截断到末尾，不会越界）
        end = start + chunk_size
        # 截取当前片段并去掉首尾空白
        piece = cleaned[start:end].strip()

        # 只收集非空片段
        if piece:
            chunks.append(piece)

        # 如果本次已经覆盖到原文末尾，立刻结束循环，避免末尾重复切出碎片
        if end >= len(cleaned):
            break

        # 窗口按步长右移，使下一块开头包含上一块末尾的 chunk_overlap 个字符
        start += step

    # 返回所有切分好的文本块
    return chunks
