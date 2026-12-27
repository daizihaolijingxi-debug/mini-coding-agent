"""核心 Coding Agent 编排引擎（手写 ReAct + 自修复循环、防死循环与全链路追踪）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from mini_agent.config import AgentConfig
from mini_agent.llm import LLMClient, TokenUsage
from mini_agent.tools.base import ToolRegistry
from mini_agent.tracer import TraceLogger

SYSTEM_PROMPT = """你是一位严谨的软件工程 Coding Agent，负责在给定的本地代码仓库中定位问题、修改代码并通过测试验证。

工作原则：
1. 先探索再修改：先用 list_files / search_code / run_command(如 pytest) 定位问题，再用 read_file 精准读取相关代码片段。
2. 最小改动原则：只修改与当前任务/Bug 直接相关的代码，不要随意格式化或重写无关逻辑。
3. 必须验证：每次修改代码后，必须调用 run_command 运行测试确认所有用例通过；若失败，请根据报错信息继续诊断修复。
4. 节省上下文：不要一次性读取无关大文件，按需按行号读取。
5. 完成汇报：确认验证通过后，停止调用工具，简洁总结：根因是什么、改了哪些文件、跑了哪些测试。
"""


@dataclass
class RunSummary:
    """单次任务执行的汇总结果。"""

    success: bool
    final_answer: str
    steps: int
    total_usage: TokenUsage
    trace_file: str


StepCallback = Callable[[str, dict[str, Any]], None]


class AgentRunner:
    """手写轻量级 Agent 执行循环（含最大步数熔断与重复调用防死循环）。"""

    def __init__(
        self,
        config: AgentConfig,
        llm: LLMClient,
        tools: ToolRegistry,
        tracer: TraceLogger,
        on_event: StepCallback | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.tools = tools
        self.tracer = tracer
        self.on_event = on_event

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        self.tracer.log(event_type, payload)
        if self.on_event:
            self.on_event(event_type, payload)

    def run(self, task: str) -> RunSummary:
        """执行完整任务闭环直到完成或触发最大步数熔断。"""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        total_usage = TokenUsage()
        recent_signatures: list[str] = []
        tool_schemas = self.tools.schemas()

        self._emit("task_start", {"task": task, "model": self.config.model, "max_steps": self.config.max_steps})

        for step in range(1, self.config.max_steps + 1):
            resp = self.llm.chat(messages=messages, tools=tool_schemas)
            total_usage.add(resp.usage)

            self._emit(
                "llm_step",
                {
                    "step": step,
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
                    },
                )
                return RunSummary(
                    success=True,
                    final_answer=resp.content,
                    steps=step,
                    total_usage=total_usage,
                    trace_file=str(self.tracer.file_path),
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
                "reason": "max_steps_reached",
            },
        )
        return RunSummary(
            success=False,
            final_answer=final_msg,
            steps=self.config.max_steps,
            total_usage=total_usage,
            trace_file=str(self.tracer.file_path),
        )
