"""工具抽象基类与注册中心（自动导出 OpenAI Function Calling Schema）。"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    """工具执行结果。"""

    success: bool
    output: str


class BaseTool(ABC):
    """所有 Agent 工具的统一抽象基类。"""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_schema(self) -> dict[str, Any]:
        """导出为 OpenAI Function Calling 标准工具定义。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """执行工具逻辑。"""


class ToolRegistry:
    """集中管理可用工具并负责参数解析与安全调度。"""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, name: str, raw_arguments: str) -> ToolResult:
        """根据工具名和 JSON 字符串参数执行工具，捕获所有异常避免崩溃主循环。"""
        tool = self.get(name)
        if not tool:
            return ToolResult(success=False, output=f"错误：未知工具 `{name}`。")

        try:
            args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            if not isinstance(args, dict):
                return ToolResult(success=False, output="错误：工具参数必须为 JSON 对象。")
        except json.JSONDecodeError as exc:
            return ToolResult(
                success=False,
                output=f"错误：工具 `{name}` 参数 JSON 解析失败（{exc}），请检查格式后重试。",
            )

        try:
            return tool.run(**args)
        except TypeError as exc:
            return ToolResult(success=False, output=f"错误：工具 `{name}` 参数不匹配（{exc}）。")
        except Exception as exc:  # noqa: BLE001
            return ToolResult(success=False, output=f"错误：工具 `{name}` 执行异常（{exc}）。")
