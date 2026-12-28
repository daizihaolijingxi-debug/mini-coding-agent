"""固定容量 LRU 缓存实现。"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any


class LRUCache:
    """最近最少使用（LRU）缓存。"""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity 必须为正整数")
        self.capacity = capacity
        self._store: OrderedDict[str, Any] = OrderedDict()

    def get(self, key: str, default: Any = None) -> Any:
        """读取键值并将该键标记为最近使用。"""
        if key not in self._store:
            return default
        # Bug: 命中后未调用 move_to_end(key)，导致最近访问的键仍被视为最久未使用
        return self._store[key]

    def put(self, key: str, value: Any) -> None:
        """写入键值对，若超过容量则淘汰最久未使用的键。"""
        if key in self._store:
            self._store[key] = value
            # Bug: 更新已有键时也未刷新到队尾
            return
        self._store[key] = value
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)

    def keys(self) -> list[str]:
        return list(self._store.keys())
