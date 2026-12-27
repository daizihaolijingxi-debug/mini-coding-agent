"""分层上下文工程引擎（轮次完整性保护 + 旧工具输出折叠 + 轻量模型滑动摘要压缩）。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from mini_agent.llm import LLMClient, TokenUsage

SUMMARY_SYSTEM_PROMPT = """你是 Coding Agent 的上下文压缩助手。请将下面早期探索步骤压缩为简明、高密度的中文结构化事实备忘（不超过 350 字），严格保留：
1. 已定位的关键文件路径、函数名与行号；
2. 已复现的报错信息与初步根因结论；
3. 已做过的代码修改及其测试结果；
4. 明确哪些思路已失败、避免重复尝试。
禁止编造未出现过的文件名或行号。"""


@dataclass
class CompactionReport:
    """单次上下文压缩的执行报告（写入 Trace 供消融分析）。"""

    applied: bool = False
    before_tokens: int = 0
    after_tokens: int = 0
    folded_tool_msgs: int = 0
    compacted_turns: int = 0
    used_fast_model: bool = False
    fast_model_usage: TokenUsage = field(default_factory=TokenUsage)


def estimate_text_tokens(text: str) -> int:
    """零依赖轻量估算中英文混合文本的 Token 数。"""
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return int(non_ascii * 1.5 + ascii_chars / 3.5) + 1


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """估算完整消息列表的总 Token 占用（含 tool_calls 参数）。"""
    total = 0
    for msg in messages:
        total += 6  # role 与结构开销
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_text_tokens(content)
        if msg.get("tool_calls"):
            total += estimate_text_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


def _group_turns(middle_messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """按完整交互轮次分组（保证 assistant(tool_calls) 与后续所有 role=tool 始终成组，避免拆分引发 400 错误）。"""
    turns: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for msg in middle_messages:
        role = msg.get("role")
        if role == "tool" and current:
            current.append(msg)
        else:
            if current:
                turns.append(current)
            current = [msg]
    if current:
        turns.append(current)
    return turns


def _fold_tool_text(text: str, keep_head: int = 220, keep_tail: int = 260) -> str:
    if len(text) <= keep_head + keep_tail + 80:
        return text
    omitted = len(text) - keep_head - keep_tail
    return f"{text[:keep_head]}\n... [历史工具输出已折叠 {omitted} 字符] ...\n{text[-keep_tail:]}"


def _rule_based_summary(turns: list[list[dict[str, Any]]]) -> str:
    """确定性规则回退摘要：在离线单测或轻量模型不可用时保证主流程不中断。"""
    lines = ["【早期探索摘要（规则压缩）】"]
    for idx, turn in enumerate(turns, start=1):
        assistant = turn[0]
        tool_names = [tc.get("function", {}).get("name", "?") for tc in assistant.get("tool_calls", [])]
        brief = (assistant.get("content") or "").strip().replace("\n", " ")[:100]
        tool_notes: list[str] = []
        for tmsg in turn[1:]:
            first_line = (tmsg.get("content") or "").strip().splitlines()[0][:80] if tmsg.get("content") else ""
            tool_notes.append(first_line)
        note_str = " | ".join(tool_notes) if tool_notes else "无工具返回"
        lines.append(f"- 第{idx}段: 动作={tool_names or ['思考']}；说明={brief or '无'}；结果={note_str}")
    return "\n".join(lines)


class ContextManager:
    """分层上下文管理器：第 1 层折叠旧工具输出，第 2 层对超预算早期轮次做轻量模型滑动摘要。"""

    def __init__(
        self,
        token_budget: int = 8000,
        keep_recent_turns: int = 3,
        llm: LLMClient | None = None,
        enabled: bool = True,
    ) -> None:
        self.token_budget = token_budget
        self.keep_recent_turns = max(1, keep_recent_turns)
        self.llm = llm
        self.enabled = enabled

    def compact_if_needed(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], CompactionReport]:
        """按需原地压缩消息上下文，始终保留 system 与原始 user 任务及最近 K 轮完整轨迹。"""
        before_tokens = estimate_messages_tokens(messages)
        report = CompactionReport(applied=False, before_tokens=before_tokens, after_tokens=before_tokens)
        if not self.enabled or len(messages) <= 2:
            return messages, report

        header = messages[:2]  # [system, original_user_task]
        turns = _group_turns(messages[2:])
        if len(turns) <= 1:
            return messages, report

        # 第 1 层：零成本折叠早于最近 2 轮的冗长 tool 输出
        folded_count = 0
        new_turns: list[list[dict[str, Any]]] = []
        recent_unfolded_start = max(0, len(turns) - 2)
        for t_idx, turn in enumerate(turns):
            if t_idx < recent_unfolded_start:
                copied_turn: list[dict[str, Any]] = []
                for msg in turn:
                    if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and len(msg["content"]) > 600:
                        folded_msg = dict(msg)
                        folded_msg["content"] = _fold_tool_text(msg["content"])
                        copied_turn.append(folded_msg)
                        folded_count += 1
                    else:
                        copied_turn.append(msg)
                new_turns.append(copied_turn)
            else:
                new_turns.append(turn)

        candidate = header + [m for t in new_turns for m in t]
        after_fold_tokens = estimate_messages_tokens(candidate)

        # 第 2 层：若折叠后仍超过预算且轮次足够，触发轻量模型滑动摘要压缩早期轮次
        compacted_turns = 0
        used_fast_model = False
        fast_usage = TokenUsage()

        if after_fold_tokens > self.token_budget and len(new_turns) > self.keep_recent_turns:
            old_turns = new_turns[: -self.keep_recent_turns]
            recent_turns = new_turns[-self.keep_recent_turns :]
            compacted_turns = len(old_turns)

            summary_text, used_fast_model, fast_usage = self._summarize_old_turns(old_turns)
            summary_msg = {
                "role": "user",
                "content": (
                    "[系统上下文压缩备忘 — 以下是之前已完成的探索摘要，请基于此继续推进，不要重复无效步骤]\n"
                    f"{summary_text}"
                ),
            }
            candidate = header + [summary_msg] + [m for t in recent_turns for m in t]

        after_tokens = estimate_messages_tokens(candidate)
        applied = (folded_count > 0) or (compacted_turns > 0)
        report = CompactionReport(
            applied=applied,
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            folded_tool_msgs=folded_count,
            compacted_turns=compacted_turns,
            used_fast_model=used_fast_model,
            fast_model_usage=fast_usage,
        )
        return candidate, report

    def _summarize_old_turns(self, old_turns: list[list[dict[str, Any]]]) -> tuple[str, bool, TokenUsage]:
        """优先调用轻量辅助模型生成摘要，失败或离线时自动降级为规则摘要。"""
        if self.llm is None:
            return _rule_based_summary(old_turns), False, TokenUsage()

        transcript_parts: list[str] = []
        for idx, turn in enumerate(old_turns, start=1):
            for msg in turn:
                role = msg.get("role", "unknown")
                content = (msg.get("content") or "")[:800]
                tcs = msg.get("tool_calls")
                tc_str = f" | tool_calls={json.dumps(tcs, ensure_ascii=False)[:400]}" if tcs else ""
                transcript_parts.append(f"[Turn {idx}][{role}] {content}{tc_str}")

        prompt_msgs = [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(transcript_parts)[:6000]},
        ]
        try:
            resp = self.llm.chat_fast(prompt_msgs, max_tokens=450)
            if resp.content.strip():
                return resp.content.strip(), True, resp.usage
        except Exception:  # noqa: BLE001
            pass

        return _rule_based_summary(old_turns), False, TokenUsage()
