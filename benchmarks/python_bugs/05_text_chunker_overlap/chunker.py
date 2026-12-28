"""RAG 滑动窗口文本切块器。"""

from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20) -> list[str]:
    """按固定窗口与重叠长度切分文本。

    规则：
    1. chunk_size 必须 > 0，overlap 必须满足 0 <= overlap < chunk_size，否则抛出 ValueError；
    2. 空字符串或纯空白返回空列表；
    3. 当最后一段已经覆盖到文本末尾时立即结束，避免产出多余的重复尾巴块。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    # Bug 1: 未校验 overlap < 0 或 overlap >= chunk_size（后者会导致步长 <= 0 死循环）
    if not text.strip():
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    # Bug 1: 非法 overlap 未抛出 ValueError，反而静默返回空列表
    if step <= 0 or overlap < 0:
        return []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append(text[start:end])
        # Bug 2: end == n 时未及时 break，会继续推进 start 产生被上一块完全包含的多余尾部碎片
        start += step
    return chunks
