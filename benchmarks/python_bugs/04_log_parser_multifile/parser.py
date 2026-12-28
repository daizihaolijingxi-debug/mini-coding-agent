"""日志行解析器。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LogRecord:
    level: str
    service: str
    message: str


def parse_log_line(line: str) -> LogRecord | None:
    """解析形如 '[error] auth: token expired' 的日志行，统一将 level 转为大写。"""
    text = line.strip()
    if not text.startswith("[") or "]" not in text:
        return None
    right_bracket = text.index("]")
    # Bug 1: 未统一转为大写（如 "[error]" 解析为 "error" 而非 "ERROR"）
    level = text[1:right_bracket].strip()
    rest = text[right_bracket + 1 :].strip()
    if ":" not in rest:
        return LogRecord(level=level, service="unknown", message=rest)
    service, message = rest.split(":", 1)
    return LogRecord(level=level, service=service.strip(), message=message.strip())
