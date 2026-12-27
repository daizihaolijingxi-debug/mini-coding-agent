"""Rich 彩色终端 CLI 入口（支持上下文压缩与 Skills 消融实验开关）。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel

from mini_agent.agent.runner import AgentRunner
from mini_agent.config import AgentConfig
from mini_agent.llm import LLMClient
from mini_agent.skills.manager import SkillManager
from mini_agent.tools.builtin import create_default_registry
from mini_agent.tracer import TraceLogger

app = typer.Typer(help="Mini Coding Agent - 轻量级自主代码修复与需求交付工具")
console = Console()


@app.callback()
def main() -> None:
    """Mini Coding Agent 命令行入口。"""


def _render_event(event_type: str, payload: dict[str, Any]) -> None:
    """实时美化输出 Agent 执行过程。"""
    if event_type == "task_start":
        console.print(
            Panel.fit(
                f"[bold cyan]主模型[/bold cyan]: {payload['model']}  |  "
                f"[bold cyan]辅助模型[/bold cyan]: {payload['fast_model']}\n"
                f"[bold cyan]最大步数[/bold cyan]: {payload['max_steps']}  |  "
                f"[bold cyan]上下文压缩[/bold cyan]: {'开' if payload['context_compact'] else '关'}  |  "
                f"[bold cyan]Skills[/bold cyan]: {'开' if payload['skills_enabled'] else '关'}\n"
                f"[bold cyan]任务[/bold cyan]: {payload['task']}",
                title="Mini Coding Agent 启动",
            )
        )
    elif event_type == "context_compacted":
        saved = max(0, payload["before_tokens_est"] - payload["after_tokens_est"])
        mode = "轻量模型摘要" if payload["used_fast_model"] else "规则折叠"
        console.print(
            f"  [magenta]⚡ 上下文压缩({mode})[/magenta] "
            f"[dim]估算 Token: {payload['before_tokens_est']} → {payload['after_tokens_est']} "
            f"(节省 ~{saved} | 折叠工具输出 {payload['folded_tool_msgs']} 条 | 摘要轮次 {payload['compacted_turns']})[/dim]"
        )
    elif event_type == "llm_step":
        step = payload["step"]
        tokens = payload["total_tokens"]
        latency = payload["latency_ms"]
        console.print(f"\n[bold yellow]▶ Step {step}[/bold yellow] [dim]({latency}ms | {tokens} tokens)[/dim]")
        if payload.get("content"):
            console.print(f"[white]{payload['content']}[/white]")
        for tc in payload.get("tool_calls", []):
            console.print(f"  [bold green]→ 调用工具[/bold green] [cyan]{tc['name']}[/cyan]({tc['arguments']})")
    elif event_type == "tool_result":
        status = "[green]OK[/green]" if payload["success"] else "[red]FAIL[/red]"
        preview = payload["output_preview"].replace("\n", " ")[:180]
        console.print(f"  [dim]← 工具返回 [{status}]: {preview}[/dim]")


@app.command()
def solve(
    repo: Path = typer.Option(..., "--repo", "-r", help="目标代码仓库目录路径"),
    task: str = typer.Option(..., "--task", "-t", help="要执行的 Bug 修复或需求描述"),
    trace_dir: Path = typer.Option(Path("traces"), "--trace-dir", help="JSONL 轨迹日志输出目录"),
    max_steps: int | None = typer.Option(None, "--max-steps", help="覆盖默认最大执行步数"),
    no_context_compact: bool = typer.Option(False, "--no-context-compact", help="关闭上下文压缩（用于消融对比）"),
    no_skills: bool = typer.Option(False, "--no-skills", help="关闭 Skills 渐进式加载（用于消融对比）"),
) -> None:
    """在指定仓库中运行 Coding Agent 解决任务。"""
    repo_path = repo.resolve()
    if not repo_path.is_dir():
        console.print(f"[bold red]错误：目标仓库目录不存在 -> {repo_path}[/bold red]")
        raise typer.Exit(code=1)

    config = AgentConfig.from_env()
    updates: dict[str, Any] = {}
    if max_steps is not None:
        updates["max_steps"] = max_steps
    if no_context_compact:
        updates["enable_context_compact"] = False
    if no_skills:
        updates["enable_skills"] = False
    if updates:
        config = replace(config, **updates)

    try:
        llm = LLMClient(config)
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc

    skill_manager = SkillManager(config.skills_dir) if config.enable_skills else None
    tools = create_default_registry(
        repo_root=repo_path,
        command_timeout=config.command_timeout,
        max_output_chars=config.max_tool_output_chars,
        skill_manager=skill_manager,
    )
    tracer = TraceLogger(trace_dir=trace_dir)
    runner = AgentRunner(
        config=config,
        llm=llm,
        tools=tools,
        tracer=tracer,
        skill_manager=skill_manager,
        on_event=_render_event,
    )

    summary = runner.run(task)
    border = "green" if summary.success else "red"
    console.print(
        Panel(
            f"{summary.final_answer}\n\n"
            f"[dim]总步数: {summary.steps} | 上下文压缩次数: {summary.compaction_count} | "
            f"Prompt Tokens: {summary.total_usage.prompt_tokens} | "
            f"Completion Tokens: {summary.total_usage.completion_tokens} | "
            f"总 Tokens: {summary.total_usage.total_tokens}\n"
            f"轨迹日志: {summary.trace_file}[/dim]",
            title="执行完成" if summary.success else "执行未完成",
            border_style=border,
        )
    )


if __name__ == "__main__":
    app()
