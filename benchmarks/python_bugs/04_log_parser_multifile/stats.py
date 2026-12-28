"""日志指标聚合模块。"""

from __future__ import annotations

from parser import parse_log_line


def summarize_error_rate(lines: list[str]) -> dict[str, float | int]:
    """统计有效日志总数、ERROR 数量与错误率（保留 4 位小数）。"""
    total = 0
    errors = 0
    for line in lines:
        rec = parse_log_line(line)
        if rec is None:
            continue
        total += 1
        if rec.level == "ERROR":
            errors += 1

    # Bug 2: total == 0 时未做保护，直接除零抛 ZeroDivisionError
    error_rate = round(errors / total, 4)
    return {"total": total, "errors": errors, "error_rate": error_rate}
