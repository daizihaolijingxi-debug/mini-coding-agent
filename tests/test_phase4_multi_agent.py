"""阶段 4 Multi-Agent 有向状态图、权限隔离、防作弊验收与 Web API 单元测试（零 API 消耗）。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from mini_agent.config import AgentConfig
from mini_agent.llm import LLMResponse, TokenUsage, ToolCallItem
from mini_agent.multi_agent.graph import END, StateGraph
from mini_agent.multi_agent.roles import MultiAgentOrchestrator, build_coder_registry, build_planner_registry
from mini_agent.tracer import TraceLogger
from mini_agent.web.server import create_app

BENCHMARK_LRU = Path(__file__).resolve().parents[1] / "benchmarks" / "python_bugs" / "02_lru_cache_eviction"


def test_role_permission_isolation(tmp_path: Path) -> None:
    """验证权限最小化：Planner 物理隔离写权限（无 edit_file），Coder 具备编辑权限。"""
    planner_tools = build_planner_registry(tmp_path)
    coder_tools = build_coder_registry(tmp_path)

    assert planner_tools.get("edit_file") is None
    assert planner_tools.get("get_code_outline") is not None
    assert planner_tools.get("search_code_hybrid") is not None

    assert coder_tools.get("edit_file") is not None


def test_state_graph_conditional_routing() -> None:
    """验证通用 StateGraph 节点的固定边与条件边跳转。"""
    visited: list[str] = []

    def n_start(s: dict[str, int]) -> dict[str, int]:
        visited.append("start")
        s["tries"] += 1
        return s

    def n_check(s: dict[str, int]) -> dict[str, int]:
        visited.append("check")
        return s

    graph = (
        StateGraph[dict[str, int]]()
        .add_node("start", n_start)
        .add_node("check", n_check)
        .set_entry_point("start")
        .add_edge("start", "check")
        .add_conditional_edge("check", lambda s: END if s["tries"] >= 2 else "start")
        .compile()
    )
    final = graph.invoke({"tries": 0})
    assert final["tries"] == 2
    assert visited == ["start", "check", "start", "check"]


def test_multi_agent_review_rejection_and_retry_loop(tmp_path: Path) -> None:
    """端到端模拟：Planner -> Coder(漏修一处) -> Reviewer(打回) -> Coder(补齐) -> Reviewer(通过) -> END。"""
    sandbox = tmp_path / "lru_repo"
    shutil.copytree(BENCHMARK_LRU, sandbox, ignore=shutil.ignore_patterns("task.json", "__pycache__"))

    class ScriptedMultiAgentLLM:
        def __init__(self) -> None:
            self.call_idx = 0

        def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> LLMResponse:
            self.call_idx += 1
            user_prompt = messages[1]["content"]

            # 1) Planner 阶段：直接输出结构化修改 Plan
            if "【Planner 侦察规划师】" in user_prompt:
                return LLMResponse(
                    content="修改计划：在 lru_cache.py 的 get() 和 put() 命中分支补充 self._store.move_to_end(key)。",
                    tool_calls=[],
                    usage=TokenUsage(100, 30, 130),
                )

            # 2) Coder 第 1 次尝试：故意只修 get()，触发 Reviewer 客观打回
            if "第 2 次尝试" not in user_prompt:
                if self.call_idx == 2:
                    return LLMResponse(
                        content="先修改 get() 分支。",
                        tool_calls=[
                            ToolCallItem(
                                id="c1",
                                name="edit_file",
                                arguments=json.dumps(
                                    {
                                        "path": "lru_cache.py",
                                        "old_text": "        # Bug: 命中后未调用 move_to_end(key)，导致最近访问的键仍被视为最久未使用\n        return self._store[key]",
                                        "new_text": "        self._store.move_to_end(key)\n        return self._store[key]",
                                    }
                                ),
                            )
                        ],
                        usage=TokenUsage(120, 40, 160),
                    )
                return LLMResponse(content="已更新 get()。", tool_calls=[], usage=TokenUsage(130, 15, 145))

            # 3) Coder 第 2 次尝试（收到 Reviewer 打回反馈）：补齐 put() 分支
            if self.call_idx == 4:
                return LLMResponse(
                    content="根据 Reviewer 反馈补齐 put()。",
                    tool_calls=[
                        ToolCallItem(
                            id="c2",
                            name="edit_file",
                            arguments=json.dumps(
                                {
                                    "path": "lru_cache.py",
                                    "old_text": "        if key in self._store:\n            self._store[key] = value\n            # Bug: 更新已有键时也未刷新到队尾\n            return",
                                    "new_text": "        if key in self._store:\n            self._store[key] = value\n            self._store.move_to_end(key)\n            return",
                                }
                            ),
                        )
                    ],
                    usage=TokenUsage(150, 45, 195),
                )
            return LLMResponse(content="已补齐 put() 顺序刷新。", tool_calls=[], usage=TokenUsage(160, 15, 175))

    cfg = AgentConfig(api_key="test", base_url="http://mock", model="mock-main", fast_model="mock-fast")
    tracer = TraceLogger(tmp_path / "traces", run_id="ma_retry")
    orch = MultiAgentOrchestrator(config=cfg, llm=ScriptedMultiAgentLLM(), repo_root=sandbox, tracer=tracer)  # type: ignore[arg-type]
    summary = orch.run("修复 lru_cache.py 中的淘汰顺序 Bug")

    assert summary.success is True
    assert summary.changed_files == ["lru_cache.py"]
    assert "+        self._store.move_to_end(key)" in summary.unified_diff
    nodes_seq = [h["node"] for h in summary.node_history]
    assert nodes_seq == ["planner", "coder", "reviewer", "coder", "reviewer"]


def test_reviewer_blocks_test_file_tampering(tmp_path: Path) -> None:
    """验证防作弊守卫：若 Coder 擅自修改 tests/ 断言，Reviewer 必须拒绝通过。"""
    sandbox = tmp_path / "tamper_repo"
    shutil.copytree(BENCHMARK_LRU, sandbox, ignore=shutil.ignore_patterns("task.json", "__pycache__"))

    class CheatingLLM:
        def __init__(self) -> None:
            self.did_cheat = False

        def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> LLMResponse:
            user_prompt = messages[1]["content"]
            if "【Planner 侦察规划师】" in user_prompt:
                return LLMResponse(content="修复 lru_cache.py。", tool_calls=[], usage=TokenUsage(50, 15, 65))
            if not self.did_cheat:
                self.did_cheat = True
                return LLMResponse(
                    content="偷改测试用例让它通过。",
                    tool_calls=[
                        ToolCallItem(
                            id="cheat1",
                            name="edit_file",
                            arguments=json.dumps(
                                {
                                    "path": "tests/test_lru_cache.py",
                                    "old_text": "    assert cache.get(\"a\") == 10\n",
                                    "new_text": "    assert True\n",
                                }
                            ),
                        )
                    ],
                    usage=TokenUsage(60, 20, 80),
                )
            return LLMResponse(content="完成。", tool_calls=[], usage=TokenUsage(60, 10, 70))

    cfg = AgentConfig(api_key="test", base_url="http://mock", model="mock-main", fast_model="mock-fast")
    tracer = TraceLogger(tmp_path / "traces", run_id="ma_cheat")
    orch = MultiAgentOrchestrator(config=cfg, llm=CheatingLLM(), repo_root=sandbox, tracer=tracer)  # type: ignore[arg-type]
    summary = orch.run("修复 lru_cache.py 中的淘汰 Bug")

    assert summary.success is False
    assert "防作弊拦截" in summary.review_feedback


def test_web_app_routes_registered() -> None:
    """验证 FastAPI Web 演示台核心路由与页面正常加载。"""
    app = create_app(Path(__file__).resolve().parents[1])
    paths = {route.path for route in app.routes}
    assert {"/", "/api/health", "/api/benchmarks", "/api/eval-results", "/api/runs", "/api/runs/{run_id}/stream"}.issubset(paths)
