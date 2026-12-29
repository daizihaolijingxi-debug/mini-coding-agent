"""轻量声明式有向状态图引擎（StateGraph：节点、固定边、条件路由边与防无限环熔断）。"""

from __future__ import annotations

import time
from typing import Any, Callable, Generic, TypeVar

StateT = TypeVar("StateT")
NodeFn = Callable[[StateT], StateT]
RouterFn = Callable[[StateT], str]
GraphEventCallback = Callable[[str, dict[str, Any]], None]

END = "__END__"


class CompiledGraph(Generic[StateT]):
    """编译后的可执行有向状态图（对标 LangGraph CompiledGraph）。"""

    def __init__(
        self,
        entry_point: str,
        nodes: dict[str, NodeFn[StateT]],
        edges: dict[str, str],
        conditional_edges: dict[str, RouterFn[StateT]],
    ) -> None:
        self.entry_point = entry_point
        self.nodes = nodes
        self.edges = edges
        self.conditional_edges = conditional_edges

    def invoke(
        self,
        state: StateT,
        max_hops: int = 12,
        on_event: GraphEventCallback | None = None,
    ) -> StateT:
        """从入口节点开始沿有向边与条件边执行状态流转，直到到达 END 或触发跳数熔断。"""
        current = self.entry_point
        hops = 0

        while current != END and hops < max_hops:
            if current not in self.nodes:
                raise ValueError(f"状态图节点不存在: {current}")
            hops += 1

            if on_event:
                on_event("graph_node_start", {"node": current, "hop": hops})

            t0 = time.perf_counter()
            state = self.nodes[current](state)
            latency_ms = int((time.perf_counter() - t0) * 1000)

            # 计算下一跳目标节点
            if current in self.conditional_edges:
                next_node = self.conditional_edges[current](state)
            elif current in self.edges:
                next_node = self.edges[current]
            else:
                next_node = END

            if on_event:
                on_event(
                    "graph_node_end",
                    {
                        "node": current,
                        "hop": hops,
                        "next_node": next_node,
                        "latency_ms": latency_ms,
                    },
                )
            current = next_node

        return state


class StateGraph(Generic[StateT]):
    """声明式状态图构建器：支持 add_node / add_edge / add_conditional_edge / compile。"""

    def __init__(self) -> None:
        self._entry_point: str | None = None
        self._nodes: dict[str, NodeFn[StateT]] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, RouterFn[StateT]] = {}

    def add_node(self, name: str, fn: NodeFn[StateT]) -> "StateGraph[StateT]":
        if name == END:
            raise ValueError(f"节点名不能使用保留字 {END}")
        self._nodes[name] = fn
        return self

    def set_entry_point(self, name: str) -> "StateGraph[StateT]":
        self._entry_point = name
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph[StateT]":
        self._edges[src] = dst
        return self

    def add_conditional_edge(self, src: str, router: RouterFn[StateT]) -> "StateGraph[StateT]":
        self._conditional_edges[src] = router
        return self

    def compile(self) -> CompiledGraph[StateT]:
        if not self._entry_point or self._entry_point not in self._nodes:
            raise ValueError("编译状态图失败：必须设置有效的入口节点 (set_entry_point)。")
        return CompiledGraph(
            entry_point=self._entry_point,
            nodes=dict(self._nodes),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
        )
