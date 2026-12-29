"""Rich 彩色终端 CLI 入口（支持上下文压缩与 Skills 消融实验开关）。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from mini_agent.agent.runner import AgentRunner
from mini_agent.config import AgentConfig
from mini_agent.eval.report import load_eval_result, render_ablation_report, render_single_report, save_eval_result
from mini_agent.eval.runner import EVAL_PROFILES, EvalRunner, discover_tasks
from mini_agent.llm import LLMClient
from mini_agent.multi_agent.roles import MultiAgentOrchestrator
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
    elif event_type == "graph_node_start":
        console.print(f"\n[bold magenta]◆ 状态图切换 -> [{payload['node'].upper()}] (Hop {payload['hop']})[/bold magenta]")
    elif event_type == "review_result":
        tag = "[bold green]PASS[/bold green]" if payload["passed"] else "[bold yellow]打回修复[/bold yellow]"
        console.print(f"  [bold cyan]★ Reviewer 独立验收[/bold cyan]: {tag} — {payload['feedback'][:220]}")
    elif event_type == "llm_step":
        step = payload["step"]
        tokens = payload["total_tokens"]
        latency = payload["latency_ms"]
        role_prefix = f"[{payload['role'].upper()}] " if payload.get("role") else ""
        console.print(f"\n[bold yellow]▶ {role_prefix}Step {step}[/bold yellow] [dim]({latency}ms | {tokens} tokens)[/dim]")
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
    mode: str = typer.Option("single", "--mode", "-m", help="执行模式: single（单 Agent） | multi（Planner→Coder→Reviewer 状态图）"),
    trace_dir: Path = typer.Option(Path("traces"), "--trace-dir", help="JSONL 轨迹日志输出目录"),
    max_steps: int | None = typer.Option(None, "--max-steps", help="覆盖默认最大执行步数"),
    no_context_compact: bool = typer.Option(False, "--no-context-compact", help="关闭上下文压缩（用于消融对比）"),
    no_skills: bool = typer.Option(False, "--no-skills", help="关闭 Skills 渐进式加载（用于消融对比）"),
) -> None:
    """在指定仓库中运行 Coding Agent 解决任务（支持单 Agent 与 Multi-Agent 状态图模式）。"""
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

    tracer = TraceLogger(trace_dir=trace_dir)

    if mode == "multi":
        orch = MultiAgentOrchestrator(
            config=config,
            llm=llm,
            repo_root=repo_path,
            tracer=tracer,
            on_event=_render_event,
        )
        m_summary = orch.run(task)
        border = "green" if m_summary.success else "red"
        console.print(
            Panel(
                f"{m_summary.final_answer}\n\n"
                f"[dim]变更文件: {m_summary.changed_files or '无'} | "
                f"总步数: {m_summary.total_steps} | 上下文压缩: {m_summary.compaction_count} | "
                f"总 Tokens: {m_summary.total_usage.total_tokens}\n"
                f"轨迹日志: {m_summary.trace_file}[/dim]",
                title="Multi-Agent 执行完成" if m_summary.success else "Multi-Agent 未通过验收",
                border_style=border,
            )
        )
        return

    skill_manager = SkillManager(config.skills_dir) if config.enable_skills else None
    tools = create_default_registry(
        repo_root=repo_path,
        command_timeout=config.command_timeout,
        max_output_chars=config.max_tool_output_chars,
        skill_manager=skill_manager,
    )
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


@app.command("eval")
def run_eval(
    suite: Path = typer.Option(Path("benchmarks/python_bugs"), "--suite", "-s", help="基准任务集目录路径"),
    profile: str = typer.Option("full", "--profile", "-p", help="配置档位: baseline | no_compact | no_skills | full"),
    limit: int | None = typer.Option(None, "--limit", "-n", help="仅评测前 N 道题（控制 Token 消耗）"),
    max_steps: int | None = typer.Option(None, "--max-steps", help="覆盖每题最大执行步数"),
    out_dir: Path = typer.Option(Path("eval_results"), "--out-dir", help="评测 JSON 与 Markdown 报告输出目录"),
    dry_run: bool = typer.Option(False, "--dry-run", help="零 API 消耗校验题库初始状态（确认每题存在待修复 Bug）"),
) -> None:
    """批量运行自动化 Eval 评测并输出客观验收报表。"""
    if profile not in EVAL_PROFILES:
        console.print(f"[bold red]无效档位 `{profile}`，可选：{', '.join(EVAL_PROFILES.keys())}[/bold red]")
        raise typer.Exit(code=1)

    suite_path = suite.resolve()
    try:
        tasks = discover_tasks(suite_path)
    except FileNotFoundError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc

    if limit is not None:
        tasks = tasks[: max(1, limit)]
    if not tasks:
        console.print(f"[bold red]基准集目录 {suite_path} 下未发现有效任务（缺少 task.json）[/bold red]")
        raise typer.Exit(code=1)

    config = AgentConfig.from_env()
    if max_steps is not None:
        config = replace(config, max_steps=max_steps)

    evaluator = EvalRunner(base_config=config, trace_dir=Path("traces/eval"))

    if dry_run:
        console.print(f"[bold cyan]开始 Dry-Run 题库基线校验（共 {len(tasks)} 题，零 API 消耗）...[/bold cyan]")
        checks = evaluator.dry_run(tasks)
        table = Table(title="基准集初始状态校验")
        table.add_column("任务 ID", style="cyan")
        table.add_column("初始测试状态")
        table.add_column("判定")
        all_valid = True
        for tid, passed, _ in checks:
            if passed:
                all_valid = False
                table.add_row(tid, "[yellow]PASSED[/yellow]", "[red]异常（初始不应通过）[/red]")
            else:
                table.add_row(tid, "[green]FAILED（符合预期）[/green]", "[green]有效题[/green]")
        console.print(table)
        if not all_valid:
            raise typer.Exit(code=1)
        return

    console.print(
        Panel.fit(
            f"[bold cyan]基准集[/bold cyan]: {suite_path.name}（共 {len(tasks)} 题）\n"
            f"[bold cyan]配置档位[/bold cyan]: {profile}  |  [bold cyan]主模型[/bold cyan]: {config.model}",
            title="Mini Coding Agent Eval 启动",
        )
    )

    result = evaluator.evaluate(
        tasks=tasks,
        suite_name=suite_path.name,
        profile=profile,
        on_progress=lambda msg: console.print(f"[yellow]{msg}[/yellow]"),
    )
    json_path = save_eval_result(result, out_dir)
    md_text = render_single_report(result)
    md_path = json_path.with_suffix(".md")
    md_path.write_text(md_text, encoding="utf-8")

    table = Table(title=f"Eval 汇总（{profile} | 通过率 {result.solve_rate:.1f}%）")
    table.add_column("任务 ID", style="cyan")
    table.add_column("验收")
    table.add_column("步数", justify="right")
    table.add_column("总 Tokens", justify="right")
    table.add_column("耗时(s)", justify="right")
    table.add_column("失败归因")
    for t in result.tasks:
        badge = "[green]PASS[/green]" if t.solved else "[red]FAIL[/red]"
        table.add_row(t.task_id, badge, str(t.steps), str(t.total_tokens), str(t.duration_sec), t.failure_reason or "-")
    console.print(table)
    console.print(f"[dim]JSON 结果: {json_path}\nMarkdown 报告: {md_path}[/dim]")


@app.command("report")
def generate_report(
    results_dir: Path = typer.Option(Path("eval_results"), "--results-dir", "-d", help="包含 eval_*.json 的结果目录"),
    output: Path = typer.Option(Path("eval_results/ablation_report.md"), "--output", "-o", help="消融对比报表输出路径"),
) -> None:
    """汇总多组不同档位的评测 JSON，生成标准 Markdown 消融实验对比表。"""
    if not results_dir.is_dir():
        console.print(f"[bold red]结果目录不存在: {results_dir}[/bold red]")
        raise typer.Exit(code=1)

    json_files = sorted(results_dir.glob("eval_*.json"))
    if not json_files:
        console.print(f"[bold yellow]未在 {results_dir} 中找到 eval_*.json 文件。[/bold yellow]")
        raise typer.Exit(code=1)

    # 每个 profile 取最新一次运行结果参与对比
    latest_by_profile = {}
    for jf in json_files:
        res = load_eval_result(jf)
        latest_by_profile[res.profile] = res

    ordered = [latest_by_profile[p] for p in EVAL_PROFILES if p in latest_by_profile]
    md = render_ablation_report(ordered)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(md, encoding="utf-8")
    console.print(Panel(md, title=f"消融对比报表已生成 -> {output}", border_style="green"))


@app.command("web")
def start_web(
    host: str = typer.Option("127.0.0.1", "--host", help="监听地址"),
    port: int = typer.Option(8000, "--port", "-p", help="监听端口"),
) -> None:
    """启动 FastAPI + SSE 实时可视化 Web 演示台（支持 Multi-Agent 协同演示与 Eval 消融大屏）。"""
    import uvicorn

    from mini_agent.web.server import create_app

    console.print(
        Panel.fit(
            f"[bold green]Mini Coding Agent Studio v0.4.0 已启动[/bold green]\n"
            f"浏览器打开: [bold cyan]http://{host}:{port}[/bold cyan]\n"
            f"[dim]按 Ctrl+C 停止服务[/dim]",
            title="Web 可视化演示台",
        )
    )
    uvicorn.run(create_app(Path.cwd()), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
