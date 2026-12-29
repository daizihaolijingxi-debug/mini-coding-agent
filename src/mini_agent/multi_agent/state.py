"""Multi-Agent 共享工作流状态与仓库文件快照/Unified Diff 计算。"""

from __future__ import annotations

import difflib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mini_agent.llm import TokenUsage
from mini_agent.tools.builtin import IGNORED_DIRS

TEXT_EXTENSIONS = {
    ".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".html", ".css", ".js", ".ts",
}


def capture_repo_snapshot(repo_root: Path) -> dict[str, str]:
    """抓取目标仓库中全部源码文本快照，用于不依赖 Git 的精准 Unified Diff 对比。"""
    snapshot: dict[str, str] = {}
    root = repo_root.resolve()
    for cur_root, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for fname in sorted(files):
            fpath = Path(cur_root) / fname
            if fpath.suffix.lower() not in TEXT_EXTENSIONS:
                continue
            try:
                rel = fpath.relative_to(root).as_posix()
                snapshot[rel] = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return snapshot


def compute_unified_diff(before: dict[str, str], after: dict[str, str]) -> tuple[list[str], str]:
    """比较前后两次快照，返回变更文件列表及标准 Unified Diff 字符串。"""
    all_files = sorted(set(before.keys()) | set(after.keys()))
    changed: list[str] = []
    diff_chunks: list[str] = []

    for rel in all_files:
        old_text = before.get(rel, "")
        new_text = after.get(rel, "")
        if old_text == new_text:
            continue
        changed.append(rel)
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        diff_chunks.append("".join(diff_lines))

    return changed, "\n".join(diff_chunks).strip()


@dataclass
class WorkflowState:
    """跨 Planner / Coder / Reviewer 节点流转的共享状态对象（对标 LangGraph State）。"""

    task: str
    repo_root: Path
    test_command: str = "pytest -q"
    initial_snapshot: dict[str, str] = field(default_factory=dict)

    # 角色交接产物（上下文隔离核心：只交接精简结构化产物，不传递原始探索日志）
    plan: str = ""
    coder_summary: str = ""
    changed_files: list[str] = field(default_factory=list)
    unified_diff: str = ""

    # Reviewer 客观验收与反思反馈
    review_passed: bool = False
    review_feedback: str = ""
    test_output: str = ""

    # 条件边跳转与防无限循环计数
    coder_attempts: int = 0
    replan_count: int = 0
    max_coder_attempts: int = 2
    max_replans: int = 1

    # 观测统计
    total_steps: int = 0
    compaction_count: int = 0
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    node_history: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
