"""Multi-Agent 有向状态图协作模块（对标 LangGraph StateGraph 范式）。"""

from mini_agent.multi_agent.graph import END, CompiledGraph, StateGraph
from mini_agent.multi_agent.roles import MultiAgentOrchestrator, MultiAgentSummary
from mini_agent.multi_agent.state import WorkflowState, capture_repo_snapshot, compute_unified_diff

__all__ = [
    "CompiledGraph",
    "END",
    "MultiAgentOrchestrator",
    "MultiAgentSummary",
    "StateGraph",
    "WorkflowState",
    "capture_repo_snapshot",
    "compute_unified_diff",
]
