"""沙箱隔离自动化 Eval 评测引擎（独立 Pytest 客观验真 + Trace 多维指标聚合 + Badcase 归因）。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from mini_agent.agent.runner import AgentRunner
from mini_agent.config import AgentConfig
from mini_agent.llm import LLMClient
from mini_agent.skills.manager import SkillManager
from mini_agent.tools.builtin import create_default_registry
from mini_agent.tracer import TraceLogger

# 标准消融实验配置档位
EVAL_PROFILES: dict[str, dict[str, bool]] = {
    "baseline": {"enable_context_compact": False, "enable_skills": False},
    "no_compact": {"enable_context_compact": False, "enable_skills": True},
    "no_skills": {"enable_context_compact": True, "enable_skills": False},
    "full": {"enable_context_compact": True, "enable_skills": True},
}


@dataclass(frozen=True)
class BenchmarkTask:
    """单个自动化评测任务的元数据。"""

    id: str
    title: str
    difficulty: str
    category: str
    task: str
    test_command: str
    source_dir: Path


@dataclass
class TaskEvalResult:
    """单道评测题的客观验收结果与开销统计。"""

    task_id: str
    title: str
    category: str
    difficulty: str
    solved: bool
    agent_reported_success: bool
    steps: int
    duration_sec: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tool_calls_total: int
    tool_calls_success: int
    compaction_count: int
    failure_reason: str = ""
    trace_file: str = ""


@dataclass
class EvalSuiteResult:
    """一整套基准任务集的汇总评测报告。"""

    suite_name: str
    profile: str
    model: str
    fast_model: str
    timestamp: str
    total_tasks: int
    solved_tasks: int
    solve_rate: float
    tool_success_rate: float
    avg_steps: float
    avg_duration_sec: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    avg_total_tokens: float
    total_compactions: int
    failure_breakdown: dict[str, int] = field(default_factory=dict)
    tasks: list[TaskEvalResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_tasks(suite_dir: Path) -> list[BenchmarkTask]:
    """扫描基准集目录，加载所有包含 task.json 的评测任务。"""
    tasks: list[BenchmarkTask] = []
    if not suite_dir.is_dir():
        raise FileNotFoundError(f"基准集目录不存在: {suite_dir}")

    for child in sorted(suite_dir.iterdir()):
        meta_path = child / "task.json"
        if not child.is_dir() or not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tasks.append(
            BenchmarkTask(
                id=meta["id"],
                title=meta.get("title", meta["id"]),
                difficulty=meta.get("difficulty", "unknown"),
                category=meta.get("category", "general"),
                task=meta["task"],
                test_command=meta.get("test_command", "pytest -q"),
                source_dir=child,
            )
        )
    return tasks


def _normalize_test_command(test_command: str) -> str:
    """将 pytest 命令规范化为当前 Python 解释器调用，确保虚拟环境与 sys.path 跨平台一致。"""
    cmd = test_command.strip()
    if cmd == "pytest" or cmd.startswith("pytest "):
        rest = cmd[len("pytest") :]
        return f'"{sys.executable}" -m pytest{rest}'
    return cmd


def run_objective_tests(repo_dir: Path, test_command: str, timeout: int = 30) -> tuple[bool, str]:
    """独立在沙箱目录下执行官方测试套件，作为唯一客观验收标准（防止模型幻觉假阳性）。"""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_dir}{os.pathsep}{existing_pp}" if existing_pp else str(repo_dir)

    cmd = _normalize_test_command(test_command)
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=repo_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, output
    except subprocess.TimeoutExpired:
        return False, f"测试验收超时（>{timeout}s）"


def parse_trace_tool_stats(trace_file: Path) -> tuple[int, int]:
    """从 JSONL 轨迹文件中统计工具总调用次数与成功次数。"""
    if not trace_file.is_file():
        return 0, 0
    total = 0
    success = 0
    for line in trace_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("event_type") == "tool_result":
            total += 1
            if rec.get("success"):
                success += 1
    return total, success


def _copy_task_to_sandbox(src_dir: Path, dst_dir: Path) -> None:
    shutil.copytree(
        src_dir,
        dst_dir,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", "task.json"),
    )


LLMFactory = Callable[[AgentConfig], Any]
ProgressCallback = Callable[[str], None]


class EvalRunner:
    """沙箱隔离自动化评测调度器。"""

    def __init__(
        self,
        base_config: AgentConfig,
        trace_dir: Path = Path("traces/eval"),
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self.base_config = base_config
        self.trace_dir = trace_dir
        self.llm_factory = llm_factory or (lambda cfg: LLMClient(cfg))

    def dry_run(self, tasks: list[BenchmarkTask]) -> list[tuple[str, bool, str]]:
        """零 API 消耗校验题库基线：确认所有任务初始状态均未通过测试（存在待修 Bug）。"""
        checks: list[tuple[str, bool, str]] = []
        for task in tasks:
            with tempfile.TemporaryDirectory(prefix=f"eval_dry_{task.id}_") as tmp:
                sandbox = Path(tmp) / task.id
                _copy_task_to_sandbox(task.source_dir, sandbox)
                passed, output = run_objective_tests(sandbox, task.test_command, timeout=self.base_config.command_timeout)
                checks.append((task.id, passed, output[:240]))
        return checks

    def _build_profile_config(self, profile: str) -> AgentConfig:
        if profile not in EVAL_PROFILES:
            valid = ", ".join(EVAL_PROFILES.keys())
            raise ValueError(f"未知评测档位 `{profile}`，可选值: {valid}")
        flags = EVAL_PROFILES[profile]
        return AgentConfig(
            api_key=self.base_config.api_key,
            base_url=self.base_config.base_url,
            model=self.base_config.model,
            fast_model=self.base_config.fast_model,
            max_steps=self.base_config.max_steps,
            max_tokens_per_call=self.base_config.max_tokens_per_call,
            command_timeout=self.base_config.command_timeout,
            llm_timeout=self.base_config.llm_timeout,
            temperature=self.base_config.temperature,
            max_tool_output_chars=self.base_config.max_tool_output_chars,
            context_token_budget=self.base_config.context_token_budget,
            context_keep_recent_turns=self.base_config.context_keep_recent_turns,
            enable_context_compact=flags["enable_context_compact"],
            enable_skills=flags["enable_skills"],
            skills_dir=self.base_config.skills_dir,
        )

    def evaluate(
        self,
        tasks: list[BenchmarkTask],
        suite_name: str,
        profile: str = "full",
        on_progress: ProgressCallback | None = None,
    ) -> EvalSuiteResult:
        """在独立临时沙箱中批量执行所有任务并聚合多维评测指标。"""
        cfg = self._build_profile_config(profile)
        results: list[TaskEvalResult] = []
        failure_breakdown: dict[str, int] = {}

        for idx, task in enumerate(tasks, start=1):
            if on_progress:
                on_progress(f"[{idx}/{len(tasks)}] 正在评测 {task.id} ({profile})...")

            start = time.perf_counter()
            run_id = f"{profile}_{task.id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            tracer = TraceLogger(self.trace_dir, run_id=run_id)

            with tempfile.TemporaryDirectory(prefix=f"eval_{task.id}_") as tmp:
                sandbox = Path(tmp) / task.id
                _copy_task_to_sandbox(task.source_dir, sandbox)

                skill_mgr = SkillManager(cfg.skills_dir) if cfg.enable_skills else None
                tools = create_default_registry(
                    repo_root=sandbox,
                    command_timeout=cfg.command_timeout,
                    max_output_chars=cfg.max_tool_output_chars,
                    skill_manager=skill_mgr,
                )

                try:
                    llm = self.llm_factory(cfg)
                    runner = AgentRunner(
                        config=cfg,
                        llm=llm,
                        tools=tools,
                        tracer=tracer,
                        skill_manager=skill_mgr,
                    )
                    summary = runner.run(task.task)
                    solved, _ = run_objective_tests(sandbox, task.test_command, timeout=cfg.command_timeout)
                    tool_total, tool_ok = parse_trace_tool_stats(Path(summary.trace_file))

                    failure_reason = ""
                    if not solved:
                        if not summary.success:
                            failure_reason = "max_steps_reached"
                        else:
                            failure_reason = "test_still_failing"
                        failure_breakdown[failure_reason] = failure_breakdown.get(failure_reason, 0) + 1

                    results.append(
                        TaskEvalResult(
                            task_id=task.id,
                            title=task.title,
                            category=task.category,
                            difficulty=task.difficulty,
                            solved=solved,
                            agent_reported_success=summary.success,
                            steps=summary.steps,
                            duration_sec=round(time.perf_counter() - start, 2),
                            prompt_tokens=summary.total_usage.prompt_tokens,
                            completion_tokens=summary.total_usage.completion_tokens,
                            total_tokens=summary.total_usage.total_tokens,
                            tool_calls_total=tool_total,
                            tool_calls_success=tool_ok,
                            compaction_count=summary.compaction_count,
                            failure_reason=failure_reason,
                            trace_file=summary.trace_file,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    failure_reason = f"runtime_error:{type(exc).__name__}"
                    failure_breakdown[failure_reason] = failure_breakdown.get(failure_reason, 0) + 1
                    results.append(
                        TaskEvalResult(
                            task_id=task.id,
                            title=task.title,
                            category=task.category,
                            difficulty=task.difficulty,
                            solved=False,
                            agent_reported_success=False,
                            steps=0,
                            duration_sec=round(time.perf_counter() - start, 2),
                            prompt_tokens=0,
                            completion_tokens=0,
                            total_tokens=0,
                            tool_calls_total=0,
                            tool_calls_success=0,
                            compaction_count=0,
                            failure_reason=failure_reason,
                            trace_file=str(tracer.file_path),
                        )
                    )

        total = len(results)
        solved_cnt = sum(1 for r in results if r.solved)
        sum_tool_total = sum(r.tool_calls_total for r in results)
        sum_tool_ok = sum(r.tool_calls_success for r in results)

        return EvalSuiteResult(
            suite_name=suite_name,
            profile=profile,
            model=cfg.model,
            fast_model=cfg.fast_model,
            timestamp=datetime.now(timezone.utc).isoformat(),
            total_tasks=total,
            solved_tasks=solved_cnt,
            solve_rate=round((solved_cnt / total) * 100, 2) if total else 0.0,
            tool_success_rate=round((sum_tool_ok / sum_tool_total) * 100, 2) if sum_tool_total else 0.0,
            avg_steps=round(sum(r.steps for r in results) / total, 2) if total else 0.0,
            avg_duration_sec=round(sum(r.duration_sec for r in results) / total, 2) if total else 0.0,
            avg_prompt_tokens=round(sum(r.prompt_tokens for r in results) / total, 1) if total else 0.0,
            avg_completion_tokens=round(sum(r.completion_tokens for r in results) / total, 1) if total else 0.0,
            avg_total_tokens=round(sum(r.total_tokens for r in results) / total, 1) if total else 0.0,
            total_compactions=sum(r.compaction_count for r in results),
            failure_breakdown=failure_breakdown,
            tasks=results,
        )
