"""三角色 Multi-Agent 协作实现（Planner 只读侦察 -> Coder 精准修改 -> Reviewer 独立验收与条件回退）。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from mini_agent.agent.runner import AgentRunner
from mini_agent.config import AgentConfig
from mini_agent.eval.runner import run_objective_tests
from mini_agent.llm import LLMClient, TokenUsage
from mini_agent.multi_agent.graph import END, StateGraph
from mini_agent.multi_agent.state import WorkflowState, capture_repo_snapshot, compute_unified_diff
from mini_agent.rag.retriever import HybridCodeSearchTool
from mini_agent.skills.manager import LoadSkillTool, SkillManager
from mini_agent.tools.ast_tools import CodeOutlineTool
from mini_agent.tools.base import ToolRegistry
from mini_agent.tools.builtin import EditFileTool, ListFilesTool, ReadFileTool, RunCommandTool, SearchCodeTool
from mini_agent.tracer import TraceLogger

EventCallback = Callable[[str, dict[str, Any]], None]

PLANNER_PROMPT_TEMPLATE = """你是 Multi-Agent 系统中的【Planner 侦察规划师】（只读权限，禁止修改文件）。

你的任务：
1. 先运行测试（如 `pytest -q --tb=short`）复现失败，并用 `get_code_outline` / `search_code_hybrid` / `read_file` 精确定位根因；
2. 不要尝试修改代码，只需输出一份**简洁、可执行的中文修改计划（Plan）**交给下游 Coder：
   - 涉及文件路径与精确函数名/行号；
   - 失败用例与问题根因；
   - 具体修改方案（明确指出哪些分支/边界条件怎么改，避免改坏其他用例）。

当前用户任务：{task}
{replan_hint}
"""

CODER_PROMPT_TEMPLATE = """你是 Multi-Agent 系统中的【Coder 代码执行者】。

请严格依据上游 Planner 给出的修改计划（及 Reviewer 的反思打回意见）完成最小化代码修复：
1. 先用 `read_file` 核对目标函数的精确缩进与完整代码；
2. 使用 `edit_file` 执行最小范围精准修改，**严禁修改或删除 tests/ 目录下的测试断言**；
3. 修改后运行 `pytest -q` 自检，确认通过后简洁汇报改动点。

原始任务：{task}

【Planner 修改计划】
{plan}
{feedback_block}
"""


def build_planner_registry(
    repo_root: Path,
    command_timeout: int = 30,
    max_output_chars: int = 4000,
    skill_manager: SkillManager | None = None,
) -> ToolRegistry:
    """Planner 专属只读工具集：权限最小化，物理隔离写权限（不注册 edit_file）。"""
    registry = ToolRegistry()
    registry.register(ListFilesTool(repo_root))
    registry.register(CodeOutlineTool(repo_root))
    registry.register(ReadFileTool(repo_root))
    registry.register(SearchCodeTool(repo_root))
    registry.register(HybridCodeSearchTool(repo_root))
    registry.register(RunCommandTool(repo_root, timeout=command_timeout, max_output_chars=max_output_chars))
    if skill_manager is not None:
        registry.register(LoadSkillTool(skill_manager))
    return registry


def build_coder_registry(
    repo_root: Path,
    command_timeout: int = 30,
    max_output_chars: int = 4000,
    skill_manager: SkillManager | None = None,
) -> ToolRegistry:
    """Coder 专属执行工具集：聚焦精准读取、局部编辑与自测。"""
    registry = ToolRegistry()
    registry.register(CodeOutlineTool(repo_root))
    registry.register(ReadFileTool(repo_root))
    registry.register(SearchCodeTool(repo_root))
    registry.register(EditFileTool(repo_root))
    registry.register(RunCommandTool(repo_root, timeout=command_timeout, max_output_chars=max_output_chars))
    if skill_manager is not None:
        registry.register(LoadSkillTool(skill_manager))
    return registry


def route_after_review(state: WorkflowState) -> str:
    """Reviewer 后的条件路由边（对标 LangGraph Conditional Edge）。"""
    if state.review_passed:
        return END
    if state.coder_attempts < state.max_coder_attempts:
        return "coder"
    if state.replan_count < state.max_replans:
        state.replan_count += 1
        state.coder_attempts = 0
        return "planner"
    return END


@dataclass
class MultiAgentSummary:
    """Multi-Agent 协同执行的最终汇总结果。"""

    success: bool
    final_answer: str
    plan: str
    changed_files: list[str]
    unified_diff: str
    review_feedback: str
    total_steps: int
    compaction_count: int
    total_usage: TokenUsage
    node_history: list[dict[str, Any]]
    trace_file: str


class MultiAgentOrchestrator:
    """基于 StateGraph 的 Planner -> Coder -> Reviewer 多智能体编排器。"""

    def __init__(
        self,
        config: AgentConfig,
        llm: LLMClient,
        repo_root: Path,
        tracer: TraceLogger,
        test_command: str = "pytest -q",
        on_event: EventCallback | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.repo_root = repo_root.resolve()
        self.tracer = tracer
        self.test_command = test_command
        self.on_event = on_event

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        self.tracer.log(event_type, payload)
        if self.on_event:
            self.on_event(event_type, payload)

    def _role_callback(self, role_name: str) -> EventCallback:
        def _cb(event_type: str, payload: dict[str, Any]) -> None:
            # 透传子 Agent 事件并标记所属角色，供 Web SSE 与 CLI 区分来源
            if self.on_event:
                self.on_event(event_type, {"role": role_name, **payload})

        return _cb

    def _run_planner(self, state: WorkflowState) -> WorkflowState:
        """Planner 节点：独立只读上下文，产出精简修改计划，释放探索日志避免污染 Coder。"""
        skill_mgr = SkillManager(self.config.skills_dir) if self.config.enable_skills else None
        tools = build_planner_registry(
            repo_root=self.repo_root,
            command_timeout=self.config.command_timeout,
            max_output_chars=self.config.max_tool_output_chars,
            skill_manager=skill_mgr,
        )
        planner_cfg = replace(self.config, max_steps=min(6, self.config.max_steps))
        runner = AgentRunner(
            config=planner_cfg,
            llm=self.llm,
            tools=tools,
            tracer=self.tracer,
            skill_manager=skill_mgr,
            on_event=self._role_callback("planner"),
        )

        replan_hint = ""
        if state.review_feedback:
            replan_hint = (
                f"\n【注意：上一轮修复经 Reviewer 多次验证未通过，触发重规划】\n"
                f"Reviewer 反馈：\n{state.review_feedback}\n请重新核查源码与根因，给出更精准的 Plan。"
            )
        prompt = PLANNER_PROMPT_TEMPLATE.format(task=state.task, replan_hint=replan_hint)
        summary = runner.run(prompt)

        state.plan = summary.final_answer
        state.total_steps += summary.steps
        state.compaction_count += summary.compaction_count
        state.total_usage.add(summary.total_usage)
        state.node_history.append({"node": "planner", "steps": summary.steps, "tokens": summary.total_usage.total_tokens})
        self._emit("plan_ready", {"role": "planner", "plan": state.plan[:1500]})
        return state

    def _run_coder(self, state: WorkflowState) -> WorkflowState:
        """Coder 节点：独立上下文，仅基于 Plan 与 Feedback 做最小范围修改。"""
        state.coder_attempts += 1
        skill_mgr = SkillManager(self.config.skills_dir) if self.config.enable_skills else None
        tools = build_coder_registry(
            repo_root=self.repo_root,
            command_timeout=self.config.command_timeout,
            max_output_chars=self.config.max_tool_output_chars,
            skill_manager=skill_mgr,
        )
        coder_cfg = replace(self.config, max_steps=min(7, self.config.max_steps))
        runner = AgentRunner(
            config=coder_cfg,
            llm=self.llm,
            tools=tools,
            tracer=self.tracer,
            skill_manager=skill_mgr,
            on_event=self._role_callback("coder"),
        )

        feedback_block = ""
        if state.review_feedback:
            feedback_block = f"\n【Reviewer 打回反馈（第 {state.coder_attempts} 次尝试，请针对性修复）】\n{state.review_feedback}"

        prompt = CODER_PROMPT_TEMPLATE.format(
            task=state.task,
            plan=state.plan,
            feedback_block=feedback_block,
        )
        summary = runner.run(prompt)

        state.coder_summary = summary.final_answer
        state.total_steps += summary.steps
        state.compaction_count += summary.compaction_count
        state.total_usage.add(summary.total_usage)
        state.node_history.append({"node": "coder", "steps": summary.steps, "tokens": summary.total_usage.total_tokens})
        return state

    def _run_reviewer(self, state: WorkflowState) -> WorkflowState:
        """Reviewer 节点：独立外部执行 pytest + Unified Diff 检查 + 防篡改测试守卫。"""
        current_snapshot = capture_repo_snapshot(self.repo_root)
        changed_files, unified_diff = compute_unified_diff(state.initial_snapshot, current_snapshot)
        state.changed_files = changed_files
        state.unified_diff = unified_diff

        self._emit(
            "diff_updated",
            {"role": "reviewer", "changed_files": changed_files, "unified_diff": unified_diff[:6000]},
        )

        # 守卫 1：防作弊检查（任务未要求改测试时，严禁修改 tests/ 目录断言）
        touched_tests = [
            f for f in changed_files if f.startswith("tests/") or "/tests/" in f or Path(f).name.startswith("test_")
        ]
        if touched_tests and "测试" not in state.task and "test" not in state.task.lower():
            state.review_passed = False
            state.review_feedback = (
                f"审查不通过（防作弊拦截）：检测到违规修改了测试文件 {touched_tests}。"
                "请还原测试文件，仅修复业务源码本身。"
            )
            state.node_history.append({"node": "reviewer", "passed": False, "reason": "modified_tests"})
            self._emit("review_result", {"role": "reviewer", "passed": False, "feedback": state.review_feedback})
            return state

        # 守卫 2：客观执行官方测试套件
        passed, test_out = run_objective_tests(
            self.repo_root,
            state.test_command,
            timeout=self.config.command_timeout,
        )
        state.test_output = test_out

        if passed and changed_files:
            state.review_passed = True
            state.review_feedback = f"验收通过！共修改 {len(changed_files)} 个文件（{', '.join(changed_files)}），全部测试通过。"
            state.final_answer = (
                f"【Multi-Agent 交付完成】\n"
                f"- 修改文件：{', '.join(changed_files)}\n"
                f"- Coder 说明：{state.coder_summary}\n"
                f"- Reviewer 结论：{state.review_feedback}"
            )
        elif passed and not changed_files:
            state.review_passed = True
            state.review_feedback = "测试已全部通过，未产生源码变更。"
            state.final_answer = state.review_feedback
        else:
            state.review_passed = False
            tail_err = test_out[-1500:] if len(test_out) > 1500 else test_out
            state.review_feedback = (
                f"独立 pytest 验收未通过（当前变更文件：{changed_files or '无'}）。\n"
                f"失败输出摘要：\n{tail_err}\n"
                "请根据上述失败断言精确修正代码逻辑。"
            )

        state.node_history.append({"node": "reviewer", "passed": state.review_passed, "changed_files": changed_files})
        self._emit(
            "review_result",
            {"role": "reviewer", "passed": state.review_passed, "feedback": state.review_feedback[:1500]},
        )
        return state

    def run(self, task: str) -> MultiAgentSummary:
        """编译并执行 Planner -> Coder -> Reviewer 有向状态图。"""
        graph = (
            StateGraph[WorkflowState]()
            .add_node("planner", self._run_planner)
            .add_node("coder", self._run_coder)
            .add_node("reviewer", self._run_reviewer)
            .set_entry_point("planner")
            .add_edge("planner", "coder")
            .add_edge("coder", "reviewer")
            .add_conditional_edge("reviewer", route_after_review)
            .compile()
        )

        init_state = WorkflowState(
            task=task,
            repo_root=self.repo_root,
            test_command=self.test_command,
            initial_snapshot=capture_repo_snapshot(self.repo_root),
        )

        self._emit(
            "multi_agent_start",
            {
                "task": task,
                "model": self.config.model,
                "fast_model": self.config.fast_model,
                "nodes": ["planner", "coder", "reviewer"],
            },
        )

        final_state = graph.invoke(init_state, max_hops=10, on_event=self._emit)
        if not final_state.review_passed and not final_state.final_answer:
            final_state.final_answer = (
                f"【Multi-Agent 达到最大重试上限未通过验收】\n最新 Reviewer 反馈：\n{final_state.review_feedback}"
            )

        self._emit(
            "multi_agent_end",
            {
                "success": final_state.review_passed,
                "total_steps": final_state.total_steps,
                "total_tokens": final_state.total_usage.total_tokens,
                "changed_files": final_state.changed_files,
            },
        )

        return MultiAgentSummary(
            success=final_state.review_passed,
            final_answer=final_state.final_answer,
            plan=final_state.plan,
            changed_files=final_state.changed_files,
            unified_diff=final_state.unified_diff,
            review_feedback=final_state.review_feedback,
            total_steps=final_state.total_steps,
            compaction_count=final_state.compaction_count,
            total_usage=final_state.total_usage,
            node_history=final_state.node_history,
            trace_file=str(self.tracer.file_path),
        )
