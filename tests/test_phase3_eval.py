"""阶段 3 自动化 Eval 评测框架单元测试（零 API 消耗：验证沙箱隔离、客观验真与消融报表）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mini_agent.config import AgentConfig
from mini_agent.eval.report import load_eval_result, render_ablation_report, render_single_report, save_eval_result
from mini_agent.eval.runner import EvalRunner, discover_tasks
from mini_agent.llm import LLMResponse, TokenUsage, ToolCallItem

BENCHMARK_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "python_bugs"


def test_discover_and_dry_run_all_benchmark_tasks(tmp_path: Path) -> None:
    tasks = discover_tasks(BENCHMARK_DIR)
    assert len(tasks) == 5

    cfg = AgentConfig(api_key="test", base_url="http://mock", model="mock-main", fast_model="mock-fast")
    evaluator = EvalRunner(base_config=cfg, trace_dir=tmp_path / "traces")
    checks = evaluator.dry_run(tasks)

    assert len(checks) == 5
    # 确认每道基准题初始状态均存在待修 Bug（测试必须失败）
    for task_id, passed, _ in checks:
        assert not passed, f"基准题 {task_id} 初始状态不应通过测试"


def test_eval_runner_sandbox_isolation_and_objective_verification(tmp_path: Path) -> None:
    """验证：1) 客观验真可识破模型嘴上说修好但实际未过测试的假阳性；2) 真正修好时判定 PASS 且不污染原题库。"""
    tasks = [t for t in discover_tasks(BENCHMARK_DIR) if t.id == "02_lru_cache_eviction"]
    assert len(tasks) == 1
    orig_file = tasks[0].source_dir / "lru_cache.py"
    orig_content = orig_file.read_text(encoding="utf-8")

    # 1) 假阳性模型：不改代码直接宣称“修好了”
    class HallucinatingLLM:
        def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> LLMResponse:
            return LLMResponse(content="我已经修好了全部 Bug！", tool_calls=[], usage=TokenUsage(80, 20, 100))

    cfg = AgentConfig(api_key="test", base_url="http://mock", model="mock-main", fast_model="mock-fast")
    eval_halluc = EvalRunner(base_config=cfg, trace_dir=tmp_path / "t1", llm_factory=lambda _: HallucinatingLLM())
    res_fail = eval_halluc.evaluate(tasks, suite_name="python_bugs", profile="baseline")

    assert res_fail.solved_tasks == 0
    assert res_fail.tasks[0].agent_reported_success is True
    assert res_fail.tasks[0].solved is False
    assert res_fail.tasks[0].failure_reason == "test_still_failing"

    # 2) 真实修复模型：精准修复 LRU 的两个 move_to_end 缺失
    class FixingLLM:
        def __init__(self) -> None:
            self.step = 0

        def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> LLMResponse:
            self.step += 1
            if self.step == 1:
                return LLMResponse(
                    content="修复 get 和 put 中的最近使用顺序刷新。",
                    tool_calls=[
                        ToolCallItem(
                            id="e1",
                            name="edit_file",
                            arguments=json.dumps(
                                {
                                    "path": "lru_cache.py",
                                    "old_text": "        # Bug: 命中后未调用 move_to_end(key)，导致最近访问的键仍被视为最久未使用\n        return self._store[key]",
                                    "new_text": "        self._store.move_to_end(key)\n        return self._store[key]",
                                }
                            ),
                        ),
                        ToolCallItem(
                            id="e2",
                            name="edit_file",
                            arguments=json.dumps(
                                {
                                    "path": "lru_cache.py",
                                    "old_text": "        if key in self._store:\n            self._store[key] = value\n            # Bug: 更新已有键时也未刷新到队尾\n            return",
                                    "new_text": "        if key in self._store:\n            self._store[key] = value\n            self._store.move_to_end(key)\n            return",
                                }
                            ),
                        ),
                    ],
                    usage=TokenUsage(120, 60, 180),
                )
            return LLMResponse(content="修复完成。", tool_calls=[], usage=TokenUsage(150, 15, 165))

    eval_fix = EvalRunner(base_config=cfg, trace_dir=tmp_path / "t2", llm_factory=lambda _: FixingLLM())
    res_pass = eval_fix.evaluate(tasks, suite_name="python_bugs", profile="full")

    assert res_pass.solved_tasks == 1
    assert res_pass.solve_rate == 100.0
    assert res_pass.tool_success_rate == 100.0
    # 确认沙箱隔离：原始基准题源码未被修改
    assert orig_file.read_text(encoding="utf-8") == orig_content

    # 验证 JSON 持久化与消融报表生成
    saved = save_eval_result(res_pass, tmp_path / "out")
    reloaded = load_eval_result(saved)
    assert reloaded.solved_tasks == 1

    single_md = render_single_report(reloaded)
    assert "02_lru_cache_eviction" in single_md and "PASS" in single_md

    ablation_md = render_ablation_report([res_fail, res_pass])
    assert "`baseline`" in ablation_md and "`full`" in ablation_md
