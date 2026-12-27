"""核心工具层与路径安全边界单元测试（零 API 消耗即可验证）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from mini_agent.config import resolve_safe_path
from mini_agent.tools.builtin import create_default_registry, truncate_output


def test_resolve_safe_path_blocks_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="路径越界"):
        resolve_safe_path(tmp_path, "../outside.txt")


def test_truncate_output_keeps_head_and_tail() -> None:
    raw = "HEAD_" + ("x" * 5000) + "_TAIL"
    truncated = truncate_output(raw, max_chars=500)
    assert truncated.startswith("HEAD_")
    assert truncated.endswith("_TAIL")
    assert "省略" in truncated


def test_read_search_edit_tools(tmp_path: Path) -> None:
    sample = tmp_path / "app.py"
    sample.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    registry = create_default_registry(tmp_path)

    list_res = registry.execute("list_files", "{}")
    assert list_res.success and "app.py" in list_res.output

    search_res = registry.execute("search_code", '{"pattern": "return a - b"}')
    assert search_res.success and "app.py:2:" in search_res.output

    read_res = registry.execute("read_file", '{"path": "app.py", "start_line": 1, "end_line": 5}')
    assert read_res.success and "   2 |     return a - b" in read_res.output

    edit_res = registry.execute(
        "edit_file",
        '{"path": "app.py", "old_text": "return a - b", "new_text": "return a + b"}',
    )
    assert edit_res.success
    assert "return a + b" in sample.read_text(encoding="utf-8")
