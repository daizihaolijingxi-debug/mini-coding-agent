"""FastAPI + SSE 实时流式推送后端（支持 Multi-Agent 沙箱演示、离线回放演示与 Eval 消融大屏）。"""

from __future__ import annotations

import asyncio
import json
import queue
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from mini_agent.agent.runner import AgentRunner
from mini_agent.config import AgentConfig
from mini_agent.eval.report import load_eval_result
from mini_agent.eval.runner import discover_tasks
from mini_agent.llm import LLMClient
from mini_agent.multi_agent.roles import MultiAgentOrchestrator
from mini_agent.skills.manager import SkillManager
from mini_agent.tools.builtin import create_default_registry
from mini_agent.tracer import TraceLogger

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RunRequest(BaseModel):
    """前端发起的演示任务请求。"""

    task_id: str = "02_lru_cache_eviction"
    mode: str = "multi"  # "multi" | "single" | "replay"
    custom_task: str | None = None


@dataclass
class RunSession:
    """单个 Web 演示会话的状态与 SSE 事件队列。"""

    run_id: str
    mode: str
    task_id: str
    events: queue.Queue[dict[str, Any] | None] = field(default_factory=queue.Queue)
    history: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False

    def push(self, event_type: str, payload: dict[str, Any]) -> None:
        evt = {"event": event_type, "data": payload, "ts": round(time.time(), 3)}
        self.history.append(evt)
        self.events.put(evt)

    def finish(self) -> None:
        self.done = True
        self.events.put(None)


def _run_offline_replay(session: RunSession, task_title: str) -> None:
    """零成本离线演示回放：模拟完整 Planner -> Coder -> Reviewer(打回) -> Coder -> Reviewer(通过) 状态流。"""
    steps: list[tuple[float, str, dict[str, Any]]] = [
        (0.2, "multi_agent_start", {"task": task_title, "model": "deepseek-ai/DeepSeek-V3 (离线演示)", "fast_model": "Qwen/Qwen2.5-7B-Instruct"}),
        (0.4, "graph_node_start", {"node": "planner", "hop": 1}),
        (0.6, "llm_step", {"role": "planner", "step": 1, "latency_ms": 620, "total_tokens": 1120, "content": "先运行 pytest 复现失败，并用 AST 大纲查看 lru_cache.py 结构。", "tool_calls": [{"name": "run_command", "arguments": '{"command": "pytest -q"}'}, {"name": "get_code_outline", "arguments": '{"path": "lru_cache.py"}'}]}),
        (0.5, "tool_result", {"role": "planner", "step": 1, "tool": "run_command", "success": False, "output_preview": "退出码: 1 | 2 failed: test_get_refreshes_recency, test_put_existing_key_refreshes_recency"}),
        (0.4, "tool_result", {"role": "planner", "step": 1, "tool": "get_code_outline", "success": True, "output_preview": "[L9-L36] class LRUCache / [L18-L23] def get / [L25-L34] def put"}),
        (0.6, "plan_ready", {"role": "planner", "plan": "根因定位：lru_cache.py 的 LRUCache.get(L18-L23) 与 put(L25-L30) 在命中已有 key 时均未调用 self._store.move_to_end(key)，导致最近访问的键仍留在队头被误淘汰。\n修改计划：在 get 和 put 命中分支补充 self._store.move_to_end(key)。"}),
        (0.3, "graph_node_end", {"node": "planner", "hop": 1, "next_node": "coder", "latency_ms": 1850}),
        (0.4, "graph_node_start", {"node": "coder", "hop": 2}),
        (0.6, "llm_step", {"role": "coder", "step": 1, "latency_ms": 740, "total_tokens": 1340, "content": "先修改 get() 分支，补充 move_to_end(key)。", "tool_calls": [{"name": "edit_file", "arguments": '{"path": "lru_cache.py", "old_text": "return self._store[key]", "new_text": "self._store.move_to_end(key)\\n        return self._store[key]"}'}]}),
        (0.5, "tool_result", {"role": "coder", "step": 1, "tool": "edit_file", "success": True, "output_preview": "成功更新文件: lru_cache.py（已返回修改点前后局部预览）"}),
        (0.3, "graph_node_end", {"node": "coder", "hop": 2, "next_node": "reviewer", "latency_ms": 1520}),
        (0.4, "graph_node_start", {"node": "reviewer", "hop": 3}),
        (0.5, "diff_updated", {"role": "reviewer", "changed_files": ["lru_cache.py"], "unified_diff": "--- a/lru_cache.py\n+++ b/lru_cache.py\n@@ -19,5 +19,5 @@\n     def get(self, key: str, default: Any = None) -> Any:\n         if key not in self._store:\n             return default\n-        # Bug: 命中后未调用 move_to_end(key)\n+        self._store.move_to_end(key)\n         return self._store[key]"}),
        (0.6, "review_result", {"role": "reviewer", "passed": False, "feedback": "独立 pytest 验收未通过：test_get_refreshes_recency 已通过，但 test_put_existing_key_refreshes_recency 仍失败。请同时修复 put() 更新已有键时的顺序刷新。"}),
        (0.3, "graph_node_end", {"node": "reviewer", "hop": 3, "next_node": "coder", "latency_ms": 480}),
        (0.4, "graph_node_start", {"node": "coder", "hop": 4}),
        (0.5, "context_compacted", {"role": "coder", "step": 1, "before_tokens_est": 8420, "after_tokens_est": 4180, "folded_tool_msgs": 3, "compacted_turns": 2, "used_fast_model": True, "fast_model_tokens": 185}),
        (0.6, "llm_step", {"role": "coder", "step": 1, "latency_ms": 680, "total_tokens": 1180, "content": "根据 Reviewer 反馈，补齐 put() 更新已有键时的 move_to_end(key)。", "tool_calls": [{"name": "edit_file", "arguments": '{"path": "lru_cache.py", "old_text": "self._store[key] = value\\n            return", "new_text": "self._store[key] = value\\n            self._store.move_to_end(key)\\n            return"}'}]}),
        (0.4, "tool_result", {"role": "coder", "step": 1, "tool": "edit_file", "success": True, "output_preview": "成功更新文件: lru_cache.py（局部预览验证缩进正确）"}),
        (0.3, "graph_node_end", {"node": "coder", "hop": 4, "next_node": "reviewer", "latency_ms": 1240}),
        (0.4, "graph_node_start", {"node": "reviewer", "hop": 5}),
        (0.5, "diff_updated", {"role": "reviewer", "changed_files": ["lru_cache.py"], "unified_diff": "--- a/lru_cache.py\n+++ b/lru_cache.py\n@@ -19,12 +19,12 @@\n     def get(self, key: str, default: Any = None) -> Any:\n         if key not in self._store:\n             return default\n-        # Bug: 命中后未调用 move_to_end(key)\n+        self._store.move_to_end(key)\n         return self._store[key]\n \n     def put(self, key: str, value: Any) -> None:\n         if key in self._store:\n             self._store[key] = value\n-            # Bug: 更新已有键时也未刷新到队尾\n+            self._store.move_to_end(key)\n             return"}),
        (0.6, "review_result", {"role": "reviewer", "passed": True, "feedback": "验收通过！共修改 1 个文件（lru_cache.py），未篡改测试文件，全部 pytest 用例 2/2 PASS。"}),
        (0.3, "graph_node_end", {"node": "reviewer", "hop": 5, "next_node": "__END__", "latency_ms": 420}),
        (0.2, "multi_agent_end", {"success": True, "total_steps": 5, "total_tokens": 3825, "changed_files": ["lru_cache.py"]}),
    ]
    for delay, evt_type, payload in steps:
        time.sleep(delay)
        session.push(evt_type, payload)
    session.finish()


def create_app(project_root: Path | None = None) -> FastAPI:
    """构建 Mini Coding Agent Web 可视化演示台 FastAPI 应用。"""
    root = (project_root or Path.cwd()).resolve()
    benchmarks_dir = root / "benchmarks" / "python_bugs"
    eval_results_dir = root / "eval_results"
    traces_dir = root / "traces" / "web"

    app = FastAPI(title="Mini Coding Agent Studio", version="0.4.0")
    sessions: dict[str, RunSession] = {}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        return HTMLResponse(html_file.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": "0.4.0", "project_root": str(root)}

    @app.get("/api/benchmarks")
    def list_benchmarks() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        if benchmarks_dir.is_dir():
            for t in discover_tasks(benchmarks_dir):
                items.append(
                    {
                        "id": t.id,
                        "title": t.title,
                        "difficulty": t.difficulty,
                        "category": t.category,
                        "task": t.task,
                        "test_command": t.test_command,
                    }
                )
        return {"benchmarks": items}

    @app.get("/api/eval-results")
    def list_eval_results() -> dict[str, Any]:
        loaded: list[dict[str, Any]] = []
        if eval_results_dir.is_dir():
            for jf in sorted(eval_results_dir.glob("eval_*.json")):
                try:
                    res = load_eval_result(jf)
                    loaded.append(res.to_dict())
                except Exception:  # noqa: BLE001
                    continue
        return {"results": loaded}

    @app.post("/api/runs")
    def start_run(req: RunRequest) -> dict[str, Any]:
        tasks_map = {t.id: t for t in discover_tasks(benchmarks_dir)} if benchmarks_dir.is_dir() else {}
        if req.task_id not in tasks_map and req.mode != "replay":
            raise HTTPException(status_code=404, detail=f"未找到基准任务: {req.task_id}")

        run_id = uuid.uuid4().hex[:10]
        session = RunSession(run_id=run_id, mode=req.mode, task_id=req.task_id)
        sessions[run_id] = session

        if req.mode == "replay":
            title = tasks_map[req.task_id].title if req.task_id in tasks_map else "LRU 缓存淘汰顺序修复（离线回放）"
            threading.Thread(target=_run_offline_replay, args=(session, title), daemon=True).start()
            return {"run_id": run_id, "mode": req.mode}

        task_obj = tasks_map[req.task_id]
        task_prompt = req.custom_task.strip() if req.custom_task and req.custom_task.strip() else task_obj.task

        def _worker() -> None:
            try:
                config = AgentConfig.from_env()
                llm = LLMClient(config)
                tracer = TraceLogger(traces_dir, run_id=f"web_{req.mode}_{run_id}")
                with tempfile.TemporaryDirectory(prefix=f"web_sandbox_{run_id}_") as tmp:
                    sandbox = Path(tmp) / task_obj.id
                    shutil.copytree(
                        task_obj.source_dir,
                        sandbox,
                        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", "task.json"),
                    )
                    if req.mode == "multi":
                        orch = MultiAgentOrchestrator(
                            config=config,
                            llm=llm,
                            repo_root=sandbox,
                            tracer=tracer,
                            test_command=task_obj.test_command,
                            on_event=session.push,
                        )
                        orch.run(task_prompt)
                    else:
                        skill_mgr = SkillManager(config.skills_dir) if config.enable_skills else None
                        tools = create_default_registry(
                            repo_root=sandbox,
                            command_timeout=config.command_timeout,
                            max_output_chars=config.max_tool_output_chars,
                            skill_manager=skill_mgr,
                        )
                        runner = AgentRunner(
                            config=config,
                            llm=llm,
                            tools=tools,
                            tracer=tracer,
                            skill_manager=skill_mgr,
                            on_event=session.push,
                        )
                        runner.run(task_prompt)
            except Exception as exc:  # noqa: BLE001
                session.push("error", {"message": str(exc)})
            finally:
                session.finish()

        threading.Thread(target=_worker, daemon=True).start()
        return {"run_id": run_id, "mode": req.mode}

    @app.get("/api/runs/{run_id}/stream")
    async def stream_run(run_id: str) -> StreamingResponse:
        session = sessions.get(run_id)
        if not session:
            raise HTTPException(status_code=404, detail="未找到对应的运行会话")

        async def _event_generator() -> AsyncGenerator[str, None]:
            while True:
                try:
                    item = await asyncio.to_thread(session.events.get, True, 15.0)
                except queue.Empty:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    yield "event: stream_end\ndata: {}\n\n"
                    break
                payload = json.dumps(item, ensure_ascii=False)
                yield f"event: message\ndata: {payload}\n\n"

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    return app
