# 3 分钟面试现场演示剧本（照着走绝对不卡壳）

> **核心原则**：现场演示**绝不要一上来就翻十几个 `.py` 文件**！先给面试官看直观的可视化系统运行效果，再只点开你背得滚瓜烂熟的 **3 段核心代码（每段不到 50 行）**。

---

## 考前 1 分钟准备工作
在 VS Code 终端运行：
```powershell
.\.venv\Scripts\Activate.ps1
mini-agent web --port 8000
```
提前在浏览器打开 `http://127.0.0.1:8000`，并在 VS Code 里只提前打开这 3 个标签页备用：
1. `src/mini_agent/multi_agent/graph.py`（状态图引擎）
2. `src/mini_agent/agent/context.py`（上下文压缩）
3. `src/mini_agent/rag/retriever.py`（AST + BM25/向量 RRF 混合检索）

---

## 第 1 分钟：展示 Web 实时协同演示（先用视觉抓住面试官）
1. 共享浏览器窗口，指着顶部 **StateGraph 流程图**说：
   > “这是我做的 `Mini Coding Agent Studio v0.4`，面向代码仓自主缺陷修复，采用 **Planner → Coder → Reviewer** 三角色有向状态图协作，后端基于 **FastAPI + SSE** 实时流式推送，每道题在临时沙箱里隔离运行，不污染原仓库。”
2. 下拉选 `02_lru_cache_eviction`，模式选 **离线回放演示（面试断网/省时间零翻车）** 或 **真实模型 Multi-Agent**，点击 **「▶ 启动沙箱演示」**。
3. 边看界面亮灯边解说 3 个关键亮点：
   - **权限与上下文隔离**：“现在亮灯的是 `Planner`，它只有只读和检索工具，物理上没有 `edit_file` 权限；定位完根因后只把一份精简 Plan 交给 `Coder`，释放大量探索上下文。”
   - **独立验收 + 条件边打回**：“`Coder` 改完交给 `Reviewer`，`Reviewer` 独立在外部跑 `pytest` 并生成右侧的红绿 Unified Diff，同时检查是否违规篡改 `tests/` 测试文件。第一次漏修了 `put()` 分支，`Reviewer` 直接通过条件边打回给 `Coder` 二次修复，同时触发了粉色的上下文压缩，第二次验证 2/2 PASS 流转至 `END`。”

---

## 第 2 分钟：切到「Eval 消融实验大屏」（用真实实测数据收尾产品演示）
点击顶部 **「Eval 消融实验大屏」** Tab，指着你的真实数据说：
> “除了演示，我专门建了 5 类多场景 Python 基准集做自动化 Eval 和消融实验。可以看到在 `DeepSeek-V3` 主推理 + `Qwen2.5-7B` 辅助压缩下，开启上下文压缩和 Skills 渐进式加载后，**客观验收通过率从 60% 提升到 80%（+20 pp），平均耗时降低 8.2%，算上 21 次轻量模型摘要开销后总 Token 依然净降 7.2%**；对比纯 `Qwen2.5-7B`（0% → 20%），也验证了强模型推理 + 弱模型压缩分级路由的性价比。”

---

## 第 3 分钟：切到 VS Code，只精准讲 3 段核心代码（面试官追问哪块点哪块）
1. **问多 Agent / LangGraph** → 点开 `graph.py`（重点指 `CompiledGraph.invoke` 和 `roles.py` 里的 `route_after_review`）：
   - “我对标 LangGraph 自己实现了极简 `StateGraph`，支持固定边和条件边；Reviewer 失败先打回 Coder，连续失败超过阈值升级打回 Planner 重规划。”
2. **问上下文工程** → 点开 `context.py`（重点指 `_group_turns` 和 `compact_if_needed`）：
   - “最核心的工程细节是 `_group_turns` 按完整轮次分组，避免切片拆散 `assistant(tool_calls)` 和 `role: tool` 报 400；两层漏斗先折叠 2 轮前长工具输出，超预算再路由给 7B 做摘要，失败自动降级规则摘要。”
3. **问代码 RAG** → 点开 `retriever.py`（重点指 AST 互斥切块和 RRF 融合）：
   - “按 AST 函数级互斥切块（class 头截到首个 `def` 前，避免短方法被重复索引抢占 Top-1），代码分词 BM25 + 轻量向量（预留 `embed_fn` 插件口对接 `bge-m3`/Milvus）+ RRF 排名融合。”

---

## 最后一句压轴展示（可选）
切回终端跑一行 `pytest tests -v`，4 秒全绿 **16 passed**：“整套框架包括状态图条件回退、防作弊拦截、上下文配对和假阳性验真，我都写了零 API 消耗的离线单元测试保障回归。”
