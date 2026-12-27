"""阶段 2 核心能力全量单元测试（零 API 消耗：AST 大纲、混合检索、Skills、上下文压缩与编排闭环）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mini_agent.agent.context import ContextManager, estimate_messages_tokens
from mini_agent.agent.runner import AgentRunner
from mini_agent.config import AgentConfig
from mini_agent.llm import LLMResponse, TokenUsage, ToolCallItem
from mini_agent.skills.manager import SkillManager
from mini_agent.tools.builtin import create_default_registry
from mini_agent.tracer import TraceLogger


def _create_sample_repo(root: Path) -> Path:
    (root / "orders.py").write_text(
        '"""订单模块。"""\n\n'
        "class DiscountEngine:\n"
        '    """处理 VIP 与优惠券折扣策略。"""\n\n'
        "    def apply_coupon(self, price: float, code: str) -> float:\n"
        '        """满 100 减 20 优惠券计算。"""\n'
        "        if code == 'SAVE20' and price > 100:\n"
        "            return price - 20\n"
        "        return price\n\n"
        "def format_currency(amount: float) -> str:\n"
        '    """格式化货币字符串。"""\n'
        "    return f'¥{amount:.2f}'\n",
        encoding="utf-8",
    )
    return root


def test_edit_file_blocks_noop_and_returns_preview(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path)
    reg = create_default_registry(repo)

    noop = reg.execute(
        "edit_file",
        json.dumps({"path": "orders.py", "old_text": "price > 100", "new_text": "price > 100"}),
    )
    assert not noop.success
    assert "完全相同" in noop.output

    ok = reg.execute(
        "edit_file",
        json.dumps({"path": "orders.py", "old_text": "price > 100", "new_text": "price >= 100"}),
    )
    assert ok.success
    assert "预览" in ok.output
    assert "price >= 100" in ok.output


def test_ast_code_outline_extracts_symbols_and_lines(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path)
    reg = create_default_registry(repo)

    res = reg.execute("get_code_outline", '{"path": "orders.py"}')
    assert res.success
    assert "class DiscountEngine" in res.output
    assert "def apply_coupon(self, price: float, code: str) -> float" in res.output
    assert "def format_currency(amount: float) -> str" in res.output
    assert "[L" in res.output


def test_hybrid_code_search_ranks_relevant_function_first(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path)
    reg = create_default_registry(repo)

    res = reg.execute("search_code_hybrid", '{"query": "优惠券 SAVE20 满减计算", "top_k": 3}')
    assert res.success
    assert "[1] orders.py:" in res.output
    assert "DiscountEngine.apply_coupon" in res.output.splitlines()[0]


def test_skill_manager_progressive_disclosure_and_dedup() -> None:
    mgr = SkillManager()
    skills = mgr.list_skills()
    names = {s.name for s in skills}
    assert {"python-bugfix", "pytest-debugging", "code-refactor"}.issubset(names)

    catalog = mgr.render_catalog()
    assert "python-bugfix" in catalog
    assert len(catalog) < 600  # 启动时只注入极简目录，控制 Token

    reg = create_default_registry(Path.cwd(), skill_manager=mgr)
    first = reg.execute("load_skill", '{"name": "python-bugfix"}')
    assert first.success and "Python Bug 修复标准流程" in first.output

    second = reg.execute("load_skill", '{"name": "python-bugfix"}')
    assert second.success and "无需重复加载" in second.output

    missing = reg.execute("load_skill", '{"name": "nonexistent"}')
    assert not missing.success


def test_context_manager_folds_and_summarizes_preserving_turn_integrity() -> None:
    class FakeFastLLM:
        def chat_fast(self, messages: list[dict[str, Any]], max_tokens: int = 450) -> LLMResponse:
            return LLMResponse(
                content="已确认 orders.py 第 8 行存在边界符号错误。",
                usage=TokenUsage(prompt_tokens=120, completion_tokens=25, total_tokens=145),
                model="fast-mock",
            )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix bug"},
    ]
    # 构造 5 轮带长工具输出的完整交互
    for i in range(1, 6):
        tc_id = f"call_{i}"
        messages.append(
            {
                "role": "assistant",
                "content": f"step {i} 探索中",
                "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            }
        )
        messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"LOG_{i}_" + ("A" * 1200) + "_END"})

    before = estimate_messages_tokens(messages)
    ctx_mgr = ContextManager(token_budget=400, keep_recent_turns=2, llm=FakeFastLLM(), enabled=True)  # type: ignore[arg-type]
    compacted, report = ctx_mgr.compact_if_needed(messages)

    assert report.applied
    assert report.used_fast_model
    assert report.compacted_turns == 3
    assert report.after_tokens < before
    # 校验轮次完整性：每条 role=tool 前面都必须有对应的 assistant(tool_calls)
    for idx, msg in enumerate(compacted):
        if msg["role"] == "tool":
            prev_roles = [m["role"] for m in compacted[:idx]]
            assert "assistant" in prev_roles
            assert compacted[idx - 1]["role"] in {"assistant", "tool"}


def test_agent_runner_end_to_end_with_mock_llm(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path)
    skill_mgr = SkillManager()
    reg = create_default_registry(repo, skill_manager=skill_mgr)
    tracer = TraceLogger(tmp_path / "traces", run_id="mock_run")

    class ScriptedLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                # 验证 System Prompt 中已注入 Skills 目录
                assert "python-bugfix" in messages[0]["content"]
                return LLMResponse(
                    content="先加载 bugfix skill 并查看代码大纲。",
                    tool_calls=[
                        ToolCallItem(id="c1", name="load_skill", arguments='{"name": "python-bugfix"}'),
                        ToolCallItem(id="c2", name="get_code_outline", arguments='{"path": "orders.py"}'),
                    ],
                    usage=TokenUsage(100, 30, 130),
                    model="mock-main",
                )
            if self.calls == 2:
                return LLMResponse(
                    content="修改边界条件。",
                    tool_calls=[
                        ToolCallItem(
                            id="c3",
                            name="edit_file",
                            arguments=json.dumps(
                                {"path": "orders.py", "old_text": "price > 100", "new_text": "price >= 100"}
                            ),
                        )
                    ],
                    usage=TokenUsage(150, 25, 175),
                    model="mock-main",
                )
            return LLMResponse(
                content="已修复 orders.py 中 SAVE20 满 100 边界条件 Bug。",
                tool_calls=[],
                usage=TokenUsage(180, 20, 200),
                model="mock-main",
            )

    cfg = AgentConfig(api_key="test", base_url="http://mock", model="mock-main", fast_model="mock-fast")
    runner = AgentRunner(config=cfg, llm=ScriptedLLM(), tools=reg, tracer=tracer, skill_manager=skill_mgr)  # type: ignore[arg-type]
    summary = runner.run("修复 SAVE20 边界 Bug")

    assert summary.success
    assert summary.steps == 3
    assert "price >= 100" in (repo / "orders.py").read_text(encoding="utf-8")
    assert Path(summary.trace_file).is_file()
