"""全链路 JSONL 执行轨迹记录器（用于调试复盘与自动化 Eval 分析）。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TraceLogger:
    """将 Agent 运行过程中的每一步事件按行写入 JSONL 文件。"""

    def __init__(self, trace_dir: Path, run_id: str | None = None) -> None:
        self.trace_dir = trace_dir
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_id = run_id or f"run_{ts}"
        self.file_path = self.trace_dir / f"{self.run_id}.jsonl"

    def log(self, event_type: str, payload: dict[str, Any]) -> None:
        """追加一条结构化事件记录。"""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "event_type": event_type,
            **payload,
        }
        with self.file_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
