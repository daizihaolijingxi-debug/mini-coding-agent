"""Eval 结果持久化与 Markdown 消融实验对比报表生成器。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from mini_agent.eval.runner import EvalSuiteResult, TaskEvalResult


def save_eval_result(result: EvalSuiteResult, out_dir: Path) -> Path:
    """将评测汇总结果保存为结构化 JSON 文件。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"eval_{result.profile}_{ts}.json"
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_eval_result(path: Path) -> EvalSuiteResult:
    """从 JSON 文件反序列化 EvalSuiteResult。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    tasks = [TaskEvalResult(**t) for t in raw.get("tasks", [])]
    return EvalSuiteResult(
        suite_name=raw["suite_name"],
        profile=raw["profile"],
        model=raw["model"],
        fast_model=raw["fast_model"],
        timestamp=raw["timestamp"],
        total_tasks=raw["total_tasks"],
        solved_tasks=raw["solved_tasks"],
        solve_rate=raw["solve_rate"],
        tool_success_rate=raw["tool_success_rate"],
        avg_steps=raw["avg_steps"],
        avg_duration_sec=raw["avg_duration_sec"],
        avg_prompt_tokens=raw["avg_prompt_tokens"],
        avg_completion_tokens=raw["avg_completion_tokens"],
        avg_total_tokens=raw["avg_total_tokens"],
        total_compactions=raw["total_compactions"],
        failure_breakdown=raw.get("failure_breakdown", {}),
        tasks=tasks,
    )


def render_single_report(result: EvalSuiteResult) -> str:
    """渲染单次评测的详细 Markdown 报告（总览 + 逐题明细 + Badcase 归因）。"""
    lines = [
        f"# Eval 评测报告（{result.suite_name} / `{result.profile}`）",
        "",
        f"- **主模型**：`{result.model}` ｜ **辅助模型**：`{result.fast_model}`",
        f"- **任务通过率**：**{result.solved_tasks}/{result.total_tasks} ({result.solve_rate:.1f}%)**",
        f"- **工具调用成功率**：{result.tool_success_rate:.1f}% ｜ **平均步数**：{result.avg_steps} ｜ **平均耗时**：{result.avg_duration_sec}s",
        f"- **平均 Token 消耗**：Prompt {result.avg_prompt_tokens:.0f} / Completion {result.avg_completion_tokens:.0f} / 总计 **{result.avg_total_tokens:.0f}**（上下文压缩 {result.total_compactions} 次）",
        "",
        "## 逐题明细",
        "",
        "| 任务 ID | 类别 | 难度 | 客观验收 | 步数 | 耗时(s) | 总 Tokens | 工具成功率 | 压缩次数 | 失败归因 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for t in result.tasks:
        status = "PASS" if t.solved else "FAIL"
        tool_rate = f"{(t.tool_calls_success / t.tool_calls_total) * 100:.0f}%" if t.tool_calls_total else "-"
        reason = t.failure_reason or "-"
        lines.append(
            f"| `{t.task_id}` | {t.category} | {t.difficulty} | **{status}** | {t.steps} | "
            f"{t.duration_sec} | {t.total_tokens} | {tool_rate} | {t.compaction_count} | {reason} |"
        )

    if result.failure_breakdown:
        lines.extend(["", "## Badcase 失败归因统计", ""])
        for reason, count in sorted(result.failure_breakdown.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"- `{reason}`: {count} 例")

    return "\n".join(lines) + "\n"


def render_ablation_report(results: list[EvalSuiteResult]) -> str:
    """将多组不同 profile 的评测结果聚合为标准 Markdown 消融实验对比表。"""
    if not results:
        return "# 消融实验对比报表\n\n(暂无可对比的评测结果)\n"

    baseline = next((r for r in results if r.profile == "baseline"), results[0])
    base_tokens = baseline.avg_total_tokens or 1.0

    lines = [
        "# 消融实验对比报表（Ablation Study）",
        "",
        f"- **基准集**：`{results[0].suite_name}`（共 {results[0].total_tasks} 题）",
        f"- **对比基准组**：`{baseline.profile}`（模型 `{baseline.model}`）",
        "",
        "| 配置档位 | 任务通过率 | 工具成功率 | 平均步数 | 平均耗时(s) | 平均 Prompt Tokens | 平均总 Tokens | Token 相对变化 | 压缩次数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in results:
        if r.profile == baseline.profile:
            delta_str = "基准"
        else:
            pct = ((r.avg_total_tokens - base_tokens) / base_tokens) * 100
            delta_str = f"{pct:+.1f}%"
        lines.append(
            f"| `{r.profile}` | **{r.solved_tasks}/{r.total_tasks} ({r.solve_rate:.1f}%)** | "
            f"{r.tool_success_rate:.1f}% | {r.avg_steps} | {r.avg_duration_sec} | "
            f"{r.avg_prompt_tokens:.0f} | {r.avg_total_tokens:.0f} | {delta_str} | {r.total_compactions} |"
        )

    return "\n".join(lines) + "\n"
