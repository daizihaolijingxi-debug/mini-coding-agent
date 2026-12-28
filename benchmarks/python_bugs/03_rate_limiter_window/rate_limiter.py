"""滑动窗口限流器。"""

from __future__ import annotations

from collections import deque


class SlidingWindowRateLimiter:
    """在长度为 window_seconds 的滑动时间窗内，最多允许 max_requests 次请求。

    约定：时间窗为左开右闭 (now - window_seconds, now]，即恰好到达 now - window_seconds
    的旧请求应视为已过期并移出窗口。
    """

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, client_id: str, now: float) -> bool:
        """判断当前时刻 now 是否允许 client_id 发起请求。"""
        q = self._buckets.setdefault(client_id, deque())
        cutoff = now - self.window_seconds

        # Bug 1: 应清理 <= cutoff 的过期时间戳，这里写成了 < cutoff
        while q and q[0] < cutoff:
            q.popleft()

        # Bug 2: 达到 max_requests 时应拒绝，这里写成了 > max_requests（导致多放行 1 次）
        if len(q) > self.max_requests:
            return False

        q.append(now)
        return True
