"""配置管理与工作区路径安全校验。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AgentConfig:
    """Agent 运行时配置。"""

    api_key: str
    base_url: str
    model: str
    fast_model: str
    max_steps: int = 12
    max_tokens_per_call: int = 2048
    command_timeout: int = 30
    temperature: float = 0.1
    max_tool_output_chars: int = 4000

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "AgentConfig":
        """从环境变量（及 .env 文件）加载配置。"""
        if env_file and env_file.exists():
            load_dotenv(env_file)
        else:
            load_dotenv()

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1").strip()
        model = os.getenv("AGENT_MODEL", "deepseek-ai/DeepSeek-V3").strip()
        fast_model = os.getenv("AGENT_FAST_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip()

        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            fast_model=fast_model,
            max_steps=int(os.getenv("AGENT_MAX_STEPS", "12")),
            max_tokens_per_call=int(os.getenv("AGENT_MAX_TOKENS_PER_CALL", "2048")),
            command_timeout=int(os.getenv("AGENT_COMMAND_TIMEOUT", "30")),
            temperature=float(os.getenv("AGENT_TEMPERATURE", "0.1")),
            max_tool_output_chars=int(os.getenv("AGENT_MAX_TOOL_OUTPUT_CHARS", "4000")),
        )


def resolve_safe_path(repo_root: Path, relative_path: str) -> Path:
    """将相对路径解析为绝对路径，并强制校验不越出目标仓库根目录。"""
    root = repo_root.resolve()
    target = (root / relative_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"路径越界被拒绝: {relative_path} 不在仓库目录 {root} 内") from exc
    return target
