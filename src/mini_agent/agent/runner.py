"""核心 Coding Agent 编排引擎（Plan-Act-Observe-Reflect 状态机、分层上下文压缩与 Skills 渐进式加载）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from mini_agent.agent.context import ContextManager
from mini_agent.config import AgentConfig
from mini_agent.llm import LLMClient, TokenUsage
from mini_agent.skills.manager import SkillManager
from mini_agent.tools.base import ToolRegistry
from mini_agent.tracer import TraceLogger

BASE_SYSTEM_PROMPT = """你是一位严谨的软件工程 Coding Agent，负责在给定的本地代码仓库中自主定位问题、修改代码并通过测试验证。

请严格遵循 Plan -> Act -> Observe -> Reflect 工作流：
1. Plan（先探查与规划）：优先运行复现测试（如 `pytest -q --tb=short`），结合 `get_code_outline` 或 `search_code_hybrid` 定位目标函数及其完整行号范围，再按需加载匹配的 Skill。
2. Act（精准读取与最小修改）：先用 `read_file` 完整读取目标函数体（严禁只读半截代码盲改），再使用 `edit_file` 做最小范围修改，不顺手格式化无关代码。
3. Observe（必须验证）：每次修改代码后，必须调用 `run_command` 运行测试确认结果。
4. Reflect（根因反思）：若测试仍失败，仔细核对实际输出与预期差异，重新分析逻辑根因，禁止重复尝试相同无效修改。
5. 完成汇报：确认全部测试通过后停止调用工具，简洁总结：问题根因、修改文件与验证结果。
"""


@dataclass
class RunSummary:
    """单次任务执行的汇总结果。"""

    success: bool
    final_answer: str
    steps: int
    total_usage: TokenUsage
    trace_file: str
    compaction_count: int = 0


StepCallback = Callable[[str, dict[str, Any]], None]


class AgentRunner:
    """分层解耦的 Coding Agent 状态机编排器。"""

    def __init__(
        self,
        config: AgentConfig,
        llm: LLMClient,
        tools: ToolRegistry,
        tracer: TraceLogger,
        context_manager: ContextManager | None = None,
        skill_manager: SkillManager | None = None,
        on_event: StepCallback | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.tools = tools
        self.tracer = tracer
        self.context_manager = context_manager or ContextManager(
            token_budget=config.context_token_budget,
            keep_recent_turns=config.context_keep_recent_turns,
            llm=llm,
            enabled=config.enable_context_compact,
        )
        self.skill_manager = skill_manager
        self.on_event = on_event

    def _build_system_prompt(self) -> str:
        if not self.config.enable_skills or self.skill_manager is None:
            return BASE_SYSTEM_PROMPT
        catalog = self.skill_manager.render_catalog()
        return f"{BASE_SYSTEM_PROMPT}\n{catalog}" if catalog else BASE_SYSTEM_PROMPT

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        self.tracer.log(event_type, payload)
        if self.on_event:
            self.on_event(event_type, payload)

    def run(self, task: str) -> RunSummary:
        """执行完整任务闭环直到完成或触发最大步数熔断。"""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": task},
        ]
        total_usage = TokenUsage()
        recent_signatures: list[str] = []
        compaction_count = 0
        tool_schemas = self.tools.schemas()

        self._emit(
            "task_start",
            {
                "task": task,
                "model": self.config.model,
                "fast_model": self.config.fast_model,
                "max_steps": self.config.max_steps,
                "context_compact": self.config.enable_context_compact,
                "skills_enabled": self.config.enable_skills,
            },
        )

        for step in range(1, self.config.max_steps + 1):
            # 调用主模型前执行分层上下文管理
            messages, compact_report = self.context_manager.compact_if_needed(messages)
            if compact_report.applied:
                compaction_count += 1
                total_usage.add(compact_report.fast_model_usage)
                self._emit(
                    "context_compacted",
                    {
                        "step": step,
                        "before_tokens_est": compact_report.before_tokens,
                        "after_tokens_est": compact_report.after_tokens,
                        "folded_tool_msgs": compact_report.folded_tool_msgs,
                        "compacted_turns": compact_report.compacted_turns,
                        "used_fast_model": compact_report.used_fast_model,
                        "fast_model_tokens": compact_report.fast_model_usage.total_tokens,
                    },
                )

            resp = self.llm.chat(messages=messages, tools=tool_schemas)
            total_usage.add(resp.usage)

            self._emit(
                "llm_step",
                {
                    "step": step,
                    "model": resp.model or self.config.model,
                    "content": resp.content,
                    "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in resp.tool_calls],
                    "latency_ms": resp.latency_ms,
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens,
                },
            )

            # 将模型回复写回消息历史
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
            if resp.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in resp.tool_calls
                ]
            messages.append(assistant_msg)

            # 无工具调用，说明模型认为任务已完成
            if not resp.tool_calls:
                self._emit(
                    "task_end",
                    {
                        "success": True,
                        "steps": step,
                        "total_tokens": total_usage.total_tokens,
                        "compaction_count": compaction_count,
                    },
                )
                return RunSummary(
                    success=True,
                    final_answer=resp.content,
                    steps=step,
                    total_usage=total_usage,
                    trace_file=str(self.tracer.file_path),
                    compaction_count=compaction_count,
                )

            # 依次执行工具并写入 Observation
            for tc in resp.tool_calls:
                sig = f"{tc.name}:{tc.arguments}"
                if len(recent_signatures) >= 2 and recent_signatures[-1] == sig and recent_signatures[-2] == sig:
                    result_output = (
                        f"系统提醒：检测到你连续重复调用相同工具与参数（{tc.name}），已拦截以防死循环。"
                        "请换一种排查思路或调整参数。"
                    )
                    success = False
                else:
                    tool_res = self.tools.execute(tc.name, tc.arguments)
                    result_output = tool_res.output
                    success = tool_res.success
                recent_signatures.append(sig)

                self._emit(
                    "tool_result",
                    {
                        "step": step,
                        "tool": tc.name,
                        "success": success,
                        "output_preview": result_output[:400],
                    },
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_output,
                    }
                )

        # 触发最大步数熔断
        final_msg = f"已达到最大允许步数（{self.config.max_steps} 步），任务提前终止。请查看 Trace 日志定位卡点。"
        self._emit(
            "task_end",
            {
                "success": False,
                "steps": self.config.max_steps,
                "total_tokens": total_usage.total_tokens,
                "compaction_count": compaction_count,
                "reason": "max_steps_reached",
            },
        )
        return RunSummary(
            success=False,
            final_answer=final_msg,
            steps=self.config.max_steps,
            total_usage=total_usage,
            trace_file=str(self.tracer.file_path),
            compaction_count=compaction_count,
        )
