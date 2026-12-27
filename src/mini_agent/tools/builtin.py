"""内置 5 个核心研发原子工具（带路径安全边界与输出截断以控制 Token 成本）。"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

from mini_agent.config import resolve_safe_path
from mini_agent.tools.base import BaseTool, ToolRegistry, ToolResult

IGNORED_DIRS = {".git", "__pycache__", ".venv", "venv", ".pytest_cache", "node_modules", ".idea", ".vscode"}


def truncate_output(text: str, max_chars: int = 4000) -> str:
    """当工具输出超长时，保留头尾关键内容（保留尾部 Traceback），折叠中间冗余行。"""
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.35)
    tail_len = max_chars - head_len
    omitted = len(text) - max_chars
    return (
        f"{text[:head_len]}\n\n"
        f"... [输出过长，已省略中间 {omitted} 个字符以节省上下文 Token] ...\n\n"
        f"{text[-tail_len:]}"
    )


class ListFilesTool(BaseTool):
    name = "list_files"
    description = "列出仓库指定目录下的文件结构（自动忽略 .git/__pycache__/.venv 等目录）。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "相对仓库根目录的路径，默认为 '.'。",
            },
            "max_depth": {
                "type": "integer",
                "description": "最大遍历深度，默认为 3。",
            },
        },
        "required": [],
    }

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def run(self, path: str = ".", max_depth: int = 3) -> ToolResult:
        target = resolve_safe_path(self.repo_root, path)
        if not target.exists():
            return ToolResult(success=False, output=f"目录不存在: {path}")

        lines: list[str] = []
        base_depth = len(target.parts)
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            current = Path(root)
            depth = len(current.parts) - base_depth
            if depth > max_depth:
                dirs.clear()
                continue
            rel_dir = current.relative_to(self.repo_root).as_posix()
            if rel_dir != ".":
                lines.append(f"[DIR]  {rel_dir}/")
            for fname in sorted(files):
                rel_file = (current / fname).relative_to(self.repo_root).as_posix()
                lines.append(f"[FILE] {rel_file}")
                if len(lines) >= 200:
                    lines.append("... [文件数量过多，已截断，请指定更具体的子目录] ...")
                    return ToolResult(success=True, output="\n".join(lines))

        return ToolResult(success=True, output="\n".join(lines) or "(空目录)")


class ReadFileTool(BaseTool):
    name = "read_file"
    description = "按行号区间读取文件内容（单次最多返回 150 行，返回结果自带行号）。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "文件相对路径。"},
            "start_line": {"type": "integer", "description": "起始行号（从 1 开始），默认 1。"},
            "end_line": {"type": "integer", "description": "结束行号（含），默认最多向后读 150 行。"},
        },
        "required": ["path"],
    }

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def run(self, path: str, start_line: int = 1, end_line: int | None = None) -> ToolResult:
        target = resolve_safe_path(self.repo_root, path)
        if not target.is_file():
            return ToolResult(success=False, output=f"文件不存在: {path}")

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, start_line)
        max_end = min(total, start + 149)
        end = min(end_line, max_end) if end_line is not None else max_end

        snippet = [f"{idx:4d} | {lines[idx - 1]}" for idx in range(start, end + 1)]
        header = f"文件: {path} (显示第 {start}-{end} 行，共 {total} 行)"
        return ToolResult(success=True, output=header + "\n" + "\n".join(snippet))


class SearchCodeTool(BaseTool):
    name = "search_code"
    description = "在仓库源码中按关键词或正则表达式搜索匹配行，快速定位函数、类或报错信息。"
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "搜索关键词或正则表达式。"},
            "path": {"type": "string", "description": "限定搜索子目录，默认 '.'。"},
        },
        "required": ["pattern"],
    }

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def run(self, pattern: str, path: str = ".") -> ToolResult:
        target = resolve_safe_path(self.repo_root, path)
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return ToolResult(success=False, output=f"正则表达式无效: {exc}")

        matches: list[str] = []
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            for fname in sorted(files):
                fpath = Path(root) / fname
                if fpath.suffix.lower() in {".pyc", ".png", ".jpg", ".pdf", ".zip", ".exe"}:
                    continue
                try:
                    content = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    continue
                rel = fpath.relative_to(self.repo_root).as_posix()
                for lineno, line in enumerate(content, start=1):
                    if regex.search(line):
                        matches.append(f"{rel}:{lineno}: {line.strip()}")
                        if len(matches) >= 30:
                            matches.append("... [匹配超过 30 条，已截断，请缩小搜索词或目录] ...")
                            return ToolResult(success=True, output="\n".join(matches))

        return ToolResult(success=True, output="\n".join(matches) or f"未找到匹配 `{pattern}` 的内容。")


class EditFileTool(BaseTool):
    name = "edit_file"
    description = "基于精确代码片段替换修改文件（old_text 必须在文件中唯一出现）。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "文件相对路径。"},
            "old_text": {"type": "string", "description": "待替换的原始精确文本块（含缩进）。"},
            "new_text": {"type": "string", "description": "替换后的新文本块。"},
        },
        "required": ["path", "old_text", "new_text"],
    }

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def run(self, path: str, old_text: str, new_text: str) -> ToolResult:
        target = resolve_safe_path(self.repo_root, path)
        if not target.is_file():
            return ToolResult(success=False, output=f"文件不存在: {path}")

        if old_text == new_text:
            return ToolResult(
                success=False,
                output=f"修改被拦截：new_text 与 old_text 完全相同，未对 {path} 产生任何改动。请重新思考修复方案。",
            )

        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            return ToolResult(
                success=False,
                output=f"修改失败：在 {path} 中未找到完全匹配的 old_text，请先 read_file 确认精确缩进与内容。",
            )
        if count > 1:
            return ToolResult(
                success=False,
                output=f"修改失败：old_text 在 {path} 中出现 {count} 次，请补充更多上下文行以保证唯一性。",
            )

        idx = content.index(old_text)
        start_line = content[:idx].count("\n") + 1
        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")

        # 自动返回修改点附近前后 8 行带行号的局部预览，避免模型改完忘记文件现状
        updated_lines = updated.splitlines()
        new_span = max(1, new_text.count("\n") + 1)
        preview_start = max(1, start_line - 6)
        preview_end = min(len(updated_lines), start_line + new_span + 6)
        snippet = [f"{ln:4d} | {updated_lines[ln - 1]}" for ln in range(preview_start, preview_end + 1)]
        return ToolResult(
            success=True,
            output=f"成功更新文件: {path}（修改点附近第 {preview_start}-{preview_end} 行预览）\n" + "\n".join(snippet),
        )


class RunCommandTool(BaseTool):
    name = "run_command"
    description = "在目标仓库目录下执行终端命令（如 pytest、python、git diff），带超时保护和输出截断。"
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "要执行的命令，如 'pytest -q'。"},
        },
        "required": ["command"],
    }

    def __init__(self, repo_root: Path, timeout: int = 30, max_output_chars: int = 4000) -> None:
        self.repo_root = repo_root
        self.timeout = timeout
        self.max_output_chars = max_output_chars

    def run(self, command: str) -> ToolResult:
        lowered = command.lower()
        blocked_patterns = ["rm -rf /", "del /s /q c:\\", "format ", "shutdown"]
        if any(pat in lowered for pat in blocked_patterns):
            return ToolResult(success=False, output=f"高危命令被拦截: {command}")

        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            return ToolResult(success=False, output=f"命令执行超时（>{self.timeout}s）: {command}")

        combined = ""
        if proc.stdout:
            combined += f"[STDOUT]\n{proc.stdout}\n"
        if proc.stderr:
            combined += f"[STDERR]\n{proc.stderr}\n"
        if not combined.strip():
            combined = "(无输出)"

        header = f"退出码: {proc.returncode}\n"
        return ToolResult(
            success=(proc.returncode == 0),
            output=header + truncate_output(combined.strip(), self.max_output_chars),
        )


def create_default_registry(
    repo_root: Path,
    command_timeout: int = 30,
    max_output_chars: int = 4000,
    skill_manager: Any | None = None,
) -> ToolRegistry:
    """构建完整研发工具注册表（基础文件/命令工具 + AST 大纲 + 混合检索 + 可选 Skills 加载）。"""
    from mini_agent.rag.retriever import HybridCodeSearchTool
    from mini_agent.skills.manager import LoadSkillTool
    from mini_agent.tools.ast_tools import CodeOutlineTool

    registry = ToolRegistry()
    registry.register(ListFilesTool(repo_root))
    registry.register(CodeOutlineTool(repo_root))
    registry.register(ReadFileTool(repo_root))
    registry.register(SearchCodeTool(repo_root))
    registry.register(HybridCodeSearchTool(repo_root))
    registry.register(EditFileTool(repo_root))
    registry.register(RunCommandTool(repo_root, timeout=command_timeout, max_output_chars=max_output_chars))
    if skill_manager is not None:
        registry.register(LoadSkillTool(skill_manager))
    return registry
