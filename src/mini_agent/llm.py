"""OpenAI 兼容大模型客户端封装（支持重试与 Token 用量统计）。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

from mini_agent.config import AgentConfig


@dataclass
class TokenUsage:
    """单次或累计 Token 统计。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "TokenUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


@dataclass
class ToolCallItem:
    """标准化的模型工具调用请求。"""

    id: str
    name: str
    arguments: str


@dataclass
class LLMResponse:
    """单次模型调用的标准化返回结果。"""

    content: str
    tool_calls: list[ToolCallItem] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: int = 0
    finish_reason: str = ""


class LLMClient:
    """基于 OpenAI 协议的统一模型调用客户端（适配硅基流动等平台）。"""

    def __init__(self, config: AgentConfig) -> None:
        if not config.api_key or config.api_key == "sk-replace-with-your-siliconflow-key":
            raise ValueError("未检测到有效的 OPENAI_API_KEY，请先复制 .env.example 为 .env 并填入硅基流动 API Key。")
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_retries: int = 3,
    ) -> LLMResponse:
        """发送对话请求，内置指数退避重试与耗时/Token 统计。"""
        target_model = model or self.config.model
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens_per_call,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        last_err: Exception | None = None
        for attempt in range(max_retries):
            start = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                latency_ms = int((time.perf_counter() - start) * 1000)
                choice = resp.choices[0]
                msg = choice.message

                tool_calls: list[ToolCallItem] = []
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        tool_calls.append(
                            ToolCallItem(
                                id=tc.id,
                                name=tc.function.name,
                                arguments=tc.function.arguments or "{}",
                            )
                        )

                usage = TokenUsage()
                if resp.usage:
                    usage = TokenUsage(
                        prompt_tokens=resp.usage.prompt_tokens or 0,
                        completion_tokens=resp.usage.completion_tokens or 0,
                        total_tokens=resp.usage.total_tokens or 0,
                    )

                return LLMResponse(
                    content=msg.content or "",
                    tool_calls=tool_calls,
                    usage=usage,
                    latency_ms=latency_ms,
                    finish_reason=choice.finish_reason or "",
                )
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_err = exc
                if attempt < max_retries - 1:
                    time.sleep(1.5 * (2**attempt))
                else:
                    raise

        raise RuntimeError(f"模型调用失败: {last_err}")
