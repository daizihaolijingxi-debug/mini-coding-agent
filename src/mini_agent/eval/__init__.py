"""自动化 Eval 评测框架与消融对比报表模块。"""

from mini_agent.eval.report import load_eval_result, render_ablation_report, render_single_report, save_eval_result
from mini_agent.eval.runner import (
    EVAL_PROFILES,
    BenchmarkTask,
    EvalRunner,
    EvalSuiteResult,
    TaskEvalResult,
    discover_tasks,
)

__all__ = [
    "BenchmarkTask",
    "EVAL_PROFILES",
    "EvalRunner",
    "EvalSuiteResult",
    "TaskEvalResult",
    "discover_tasks",
    "load_eval_result",
    "render_ablation_report",
    "render_single_report",
    "save_eval_result",
]
