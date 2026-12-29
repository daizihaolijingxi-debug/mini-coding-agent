# Mini Coding Agent Studio

面向 Python 代码仓的自主缺陷修复与需求交付 Multi-Agent 系统。核心包含**声明式有向状态图（对标 LangGraph）**、**三角色权限/上下文隔离协作（Planner → Coder → Reviewer）**、**AST 代码大纲与混合 RAG**、**分层上下文工程**、**声明式 Skills 渐进式披露**、**沙箱隔离自动化 Eval 评测框架**以及 **FastAPI + SSE 实时可视化 Web 演示台**。

## 系统架构（v0.4.0）

```text
                       ┌─────────────────────────────────────────────┐
                       │    FastAPI + SSE 实时可视化 Web 演示台       │
                       │  (状态图高亮 · 实时轨迹 · 红绿Diff · Eval大屏) │
                       └──────────────────────┬──────────────────────┘
                                              ▼
     [任务输入] ──▶ Planner（只读侦察：AST大纲 / 混合RAG / Skills / 输出Plan）
                       ▲                                    │
                       │ (连续失败升级重规划)                 ▼ (上下文隔离移交)
                       │                            Coder（精准局部编辑 + 自测）
                       │                                    │
                       └──────── Reviewer（独立Pytest验收 + Unified Diff + 防篡改测试守卫）
                                    ├─ 失败未超限 ──▶ 条件边打回 Coder
                                    └─ 验收通过   ──▶ END 交付
```

## 快速开始

### 1. 安装与配置

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
# 在 .env 中填入你的 OpenAI 兼容 API Key（如硅基流动）
```

### 2. 启动可视化 Web 演示台（推荐演示方式）

```powershell
mini-agent web --port 8000
# 浏览器打开 http://127.0.0.1:8000
# 支持「离线回放演示」「真实 Multi-Agent 状态图」「Single-Agent」以及「Eval 消融实验大屏」
```

### 3. 命令行单/多 Agent 运行与自动化评测

```powershell
# 运行全量离线单元测试（16 项，零 API 消耗）
pytest tests -v

# Multi-Agent 状态图模式修复 Bug
mini-agent solve --repo examples/demo_buggy_repo --mode multi --task "运行 pytest 定位并修复代码中的 Bug，直到所有测试通过。"

# 自动化 Eval 评测与消融对比报表
mini-agent eval --suite benchmarks/python_bugs --dry-run
mini-agent eval --suite benchmarks/python_bugs --profile baseline
mini-agent eval --suite benchmarks/python_bugs --profile full
mini-agent report --results-dir eval_results --output eval_results/ablation_report.md
```

## 实测消融实验结果（Ablation Study）

在内置 `benchmarks/python_bugs`（5 类多场景 Python Bug 任务集，单题上限 12 步，外部沙箱独立 `pytest` 客观验真）上，围绕**底座模型能力**与**上下文压缩 + Skills 策略**开展实测对比（辅助摘要模型均为 `Qwen/Qwen2.5-7B-Instruct`）：

| 底座主模型 | 配置档位 | 任务通过率 | 工具成功率 | 平均步数 | 平均耗时 | 平均 Prompt Tokens | 平均总 Tokens | Token 相对变化 | 压缩次数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-7B-Instruct` | `baseline` | 0/5 (0.0%) | 51.0% | 9.2 | 74.77s | 24,467 | 25,863 | 基准 | 0 |
| `Qwen/Qwen2.5-7B-Instruct` | `full` | **1/5 (20.0%)** | **64.8%** | 9.6 | **71.41s** | 26,760 | 29,226 | +13.0% *(早停偏差)* | 10 |
| `deepseek-ai/DeepSeek-V3` | `baseline` | 3/5 (60.0%) | 62.7% | 11.2 | 65.64s | 32,099 | 33,387 | 基准 | 0 |
| `deepseek-ai/DeepSeek-V3` | `full` | **4/5 (80.0%)** | **63.5%** | **11.0** | **60.27s** | **29,570** | **30,981** | **-7.2%** *(Prompt -7.9%)* | 21 |

## 版本演进

- **v0.1.0（Phase 1）**：核心 ReAct 循环、5 大原子工具、路径安全边界、JSONL Trace 落盘与演示仓库。
- **v0.2.0（Phase 2）**：AST 代码大纲、AST+BM25/向量 RRF 混合检索、分层上下文压缩（旧输出折叠 + 轻量模型滑动摘要）、声明式 Skills 渐进式加载、单步超时与无效编辑拦截。
- **v0.3.0（Phase 3）**：内置 5 场景 Python Bug 基准集、临时沙箱隔离 Eval 评测引擎、独立 Pytest 客观验真、Badcase 归因与 Markdown 消融对比报表。
- **v0.4.0（Phase 4）**：轻量有向状态图引擎 `StateGraph`、三角色 Multi-Agent 协作（`Planner → Coder → Reviewer` 权限/上下文隔离与防作弊守卫）、FastAPI + SSE 实时可视化 Web 演示台。
