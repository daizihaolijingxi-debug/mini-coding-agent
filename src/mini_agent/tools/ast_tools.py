"""AST 代码骨架大纲抽取工具（支持 tree-sitter 可选加速与 Python 标准库 ast 零依赖解析）。"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mini_agent.config import resolve_safe_path
from mini_agent.tools.base import BaseTool, ToolResult
from mini_agent.tools.builtin import IGNORED_DIRS


@dataclass(frozen=True)
class CodeSymbol:
    """代码中的结构化符号（类、方法或函数）。"""

    file_path: str
    kind: str  # "class" | "method" | "function"
    name: str
    signature: str
    start_line: int
    end_line: int
    docstring: str = ""
    code: str = ""


def _format_arguments(args: ast.arguments) -> str:
    """将 Python AST 参数列表格式化为可读函数签名。"""
    parts: list[str] = []
    all_args = list(args.posonlyargs) + list(args.args)
    defaults_offset = len(all_args) - len(args.defaults)
    for idx, arg in enumerate(all_args):
        ann = f": {ast.unparse(arg.annotation)}" if arg.annotation else ""
        default_idx = idx - defaults_offset
        default = f" = {ast.unparse(args.defaults[default_idx])}" if default_idx >= 0 else ""
        parts.append(f"{arg.arg}{ann}{default}")
    if args.vararg:
        ann = f": {ast.unparse(args.vararg.annotation)}" if args.vararg.annotation else ""
        parts.append(f"*{args.vararg.arg}{ann}")
    for kwarg, kwdef in zip(args.kwonlyargs, args.kw_defaults):
        ann = f": {ast.unparse(kwarg.annotation)}" if kwarg.annotation else ""
        default = f" = {ast.unparse(kwdef)}" if kwdef is not None else ""
        parts.append(f"{kwarg.arg}{ann}{default}")
    if args.kwarg:
        ann = f": {ast.unparse(args.kwarg.annotation)}" if args.kwarg.annotation else ""
        parts.append(f"**{args.kwarg.arg}{ann}")
    return ", ".join(parts)


def _first_doc_line(node: ast.AST) -> str:
    doc = ast.get_docstring(node) or ""
    return doc.strip().splitlines()[0].strip() if doc.strip() else ""


def extract_python_symbols(file_path: Path, rel_path: str) -> list[CodeSymbol]:
    """提取单个 Python 文件中的类、方法与函数符号及精确行号范围。"""
    source = file_path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    symbols: list[CodeSymbol] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            sig = f"{prefix} {node.name}({_format_arguments(node.args)}){ret}"
            start = node.lineno
            end = node.end_lineno or start
            symbols.append(
                CodeSymbol(
                    file_path=rel_path,
                    kind="function",
                    name=node.name,
                    signature=sig,
                    start_line=start,
                    end_line=end,
                    docstring=_first_doc_line(node),
                    code="\n".join(lines[start - 1 : end]),
                )
            )
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            sig = f"class {node.name}({bases})" if bases else f"class {node.name}"
            start = node.lineno
            end = node.end_lineno or start
            symbols.append(
                CodeSymbol(
                    file_path=rel_path,
                    kind="class",
                    name=node.name,
                    signature=sig,
                    start_line=start,
                    end_line=end,
                    docstring=_first_doc_line(node),
                    code="\n".join(lines[start - 1 : end]),
                )
            )
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                    ret = f" -> {ast.unparse(child.returns)}" if child.returns else ""
                    m_sig = f"{prefix} {child.name}({_format_arguments(child.args)}){ret}"
                    m_start = child.lineno
                    m_end = child.end_lineno or m_start
                    symbols.append(
                        CodeSymbol(
                            file_path=rel_path,
                            kind="method",
                            name=f"{node.name}.{child.name}",
                            signature=m_sig,
                            start_line=m_start,
                            end_line=m_end,
                            docstring=_first_doc_line(child),
                            code="\n".join(lines[m_start - 1 : m_end]),
                        )
                    )

    return symbols


class CodeOutlineTool(BaseTool):
    """抽取 Python 文件或目录的 AST 骨架大纲，帮助 Agent 先定位行号再精准读取。"""

    name = "get_code_outline"
    description = (
        "解析 Python 源码 AST，返回文件或目录下所有类、方法与函数的签名、起止行号和简要文档注释。"
        "在阅读大文件前优先调用此工具以节省上下文 Token。"
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "相对仓库根目录的 .py 文件路径或目录路径，默认 '.'。",
            }
        },
        "required": [],
    }

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def run(self, path: str = ".") -> ToolResult:
        target = resolve_safe_path(self.repo_root, path)
        if not target.exists():
            return ToolResult(success=False, output=f"路径不存在: {path}")

        py_files: list[Path] = []
        if target.is_file():
            if target.suffix != ".py":
                return ToolResult(success=False, output=f"当前仅支持解析 .py 文件大纲: {path}")
            py_files.append(target)
        else:
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
                for fname in sorted(files):
                    if fname.endswith(".py"):
                        py_files.append(Path(root) / fname)

        if not py_files:
            return ToolResult(success=True, output=f"路径 `{path}` 下未找到 Python 源文件。")

        lines: list[str] = []
        for fpath in py_files[:40]:
            rel = fpath.relative_to(self.repo_root).as_posix()
            symbols = extract_python_symbols(fpath, rel)
            if not symbols:
                continue
            lines.append(f"=== {rel} ===")
            for sym in symbols:
                indent = "  " if sym.kind == "method" else ""
                doc_part = f"  # {sym.docstring}" if sym.docstring else ""
                lines.append(f"{indent}[L{sym.start_line}-L{sym.end_line}] {sym.signature}{doc_part}")

        if len(py_files) > 40:
            lines.append("... [文件数量超过 40 个，已截断，请指定更具体的子目录] ...")

        return ToolResult(success=True, output="\n".join(lines) or "未提取到类或函数定义。")
