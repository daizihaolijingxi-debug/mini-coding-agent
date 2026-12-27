"""声明式 Markdown Skills 管理器与按需加载工具（Progressive Disclosure）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mini_agent.tools.base import BaseTool, ToolResult


@dataclass(frozen=True)
class SkillItem:
    """单个声明式 Skill 的元信息与完整规范内容。"""

    name: str
    description: str
    content: str
    source_path: Path


def _parse_frontmatter(raw: str, fallback_name: str) -> tuple[str, str, str]:
    """轻量解析 Markdown 顶部 YAML Frontmatter（零外部依赖）。"""
    text = raw.lstrip("\ufeff")
    if not text.startswith("---"):
        return fallback_name, "研发通用操作规范。", text.strip()

    parts = text.split("---", 2)
    if len(parts) < 3:
        return fallback_name, "研发通用操作规范。", text.strip()

    meta_block, body = parts[1], parts[2].strip()
    name = fallback_name
    description = "研发通用操作规范。"
    for line in meta_block.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip().lower()
        val = val.strip().strip('"').strip("'")
        if key == "name" and val:
            name = val
        elif key == "description" and val:
            description = val
    return name, description, body


class SkillManager:
    """扫描并管理声明式 Markdown Skills，实现渐进式按需披露。"""

    def __init__(self, skills_dir: Path | None = None) -> None:
        self.skills_dir = skills_dir or self._default_skills_dir()
        self._skills: dict[str, SkillItem] = {}
        self._loaded_names: set[str] = set()
        self.reload()

    @staticmethod
    def _default_skills_dir() -> Path:
        # 默认指向项目根目录下的 skills/ 文件夹
        return Path(__file__).resolve().parents[3] / "skills"

    def reload(self) -> None:
        self._skills.clear()
        if not self.skills_dir.is_dir():
            return
        for md_file in sorted(self.skills_dir.glob("*.md")):
            raw = md_file.read_text(encoding="utf-8")
            name, desc, body = _parse_frontmatter(raw, fallback_name=md_file.stem)
            self._skills[name] = SkillItem(
                name=name,
                description=desc,
                content=body,
                source_path=md_file,
            )

    def list_skills(self) -> list[SkillItem]:
        return list(self._skills.values())

    def get(self, name: str) -> SkillItem | None:
        return self._skills.get(name)

    def render_catalog(self) -> str:
        """生成极简 Skill 目录清单（仅名称+简介），用于注入 System Prompt 降低 Token 占用。"""
        if not self._skills:
            return ""
        lines = [
            "可用专项 Skills（渐进式按需加载：若任务命中以下场景，请先调用 load_skill(name) 获取完整排障与编码规范）："
        ]
        for item in self._skills.values():
            lines.append(f"- `{item.name}`: {item.description}")
        return "\n".join(lines)

    def mark_loaded(self, name: str) -> bool:
        """标记 Skill 已加载，返回是否之前已加载过。"""
        already = name in self._loaded_names
        self._loaded_names.add(name)
        return already


class LoadSkillTool(BaseTool):
    """按需将指定 Skill 的完整规范加载到上下文中。"""

    name = "load_skill"
    description = "按需加载指定名称的研发 Skill 完整操作指南，用于指导 Bug 修复、Pytest 调试或代码重构。"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Skill 名称（来自系统提示中的可用 Skills 清单）。"},
        },
        "required": ["name"],
    }

    def __init__(self, manager: SkillManager) -> None:
        self.manager = manager

    def run(self, name: str) -> ToolResult:
        skill = self.manager.get(name)
        if not skill:
            available = ", ".join(s.name for s in self.manager.list_skills()) or "(无)"
            return ToolResult(success=False, output=f"未找到 Skill `{name}`。可用 Skills: {available}")

        if self.manager.mark_loaded(name):
            return ToolResult(
                success=True,
                output=f"Skill `{name}` 已在当前会话中加载过，请直接遵循上下文中已有的规范执行，无需重复加载。",
            )
        return ToolResult(success=True, output=f"=== Skill 已加载: {skill.name} ===\n{skill.content}")
