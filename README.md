# Mini Coding Agent

面向 Python 代码仓的轻量级自主缺陷修复与需求交付 Agent。核心编排状态机、AST 代码检索、分层上下文工程、声明式 Skills、全链路 Trace 观测与沙箱隔离自动化 Eval 评测框架均采用零重型框架依赖的模块化 Python 实现。

## 核心架构

```text
mini-coding-agent/
├── benchmarks/python_bugs/         # 5 套多场景 Python Bug 自动化基准任务集
│   ├── 01_discount_boundary/       # 业务逻辑边界与优惠叠加
│   ├── 02_lru_cache_eviction/      # LRU 缓存淘汰顺序
│   ├── 03_rate_limiter_window/     # 滑动窗口限流时间边界
│   ├── 04_log_parser_multifile/    # 跨文件日志解析与指标统计
│   └── 05_text_chunker_overlap/    # RAG 文本重叠切块器边界
├── skills/                         # 声明式 Markdown Skills 规范库（渐进式按需加载）
│   ├── python-bugfix.md
│   ├── pytest-debugging.md
│   └── code-refactor.md
└── src/mini_agent/
    ├── config.py                   # 运行配置与工作区路径安全边界校验
    ├── llm.py                      # OpenAI 兼容客户端（超时、重试、主/辅模型分级路由）
    ├── tracer.py                   # 全链路 JSONL 执行轨迹记录
    ├── agent/
    │   ├── context.py              # 分层上下文工程（轮次完整性保护 + 旧输出折叠 + 轻量模型摘要）
    │   └── runner.py               # Plan-Act-Observe-Reflect 状态机编排、步数熔断与死循环拦截
    ├── tools/
    │   ├── base.py                 # ToolRegistry 调度中心与 JSON Schema 导出
    │   ├── builtin.py              # list_files / read_file / search_code / edit_file / run_command
    │   └── ast_tools.py            # AST 代码骨架大纲抽取（get_code_outline）
    ├── rag/
    │   └── retriever.py            # AST 语义切分 + BM25/向量 RRF 混合召回（search_code_hybrid）
    ├── skills/
    │   └── manager.py              # Markdown Skills 渐进式披露与 load_skill 工具
    ├── eval/
    │   ├── runner.py               # 临时沙箱隔离执行 + 独立 Pytest 客观验真 + Badcase 归因
    │   └── report.py               # JSON 落盘与 Markdown 消融对比报表生成器
    └── cli.py                      # Rich 彩色终端入口（solve / eval / report）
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

### 2. 运行全量离线单元测试（零 API 消耗）

```powershell
pytest tests -v
```

### 3. 单任务自主修 Bug

```powershell
mini-agent solve --repo examples/demo_buggy_repo --task "运行 pytest 定位并修复代码中的 Bug，直到所有测试通过。"
```

### 4. 自动化 Eval 评测与消融实验对比

```powershell
# 1) 零 API 消耗校验基准题库初始状态（确认每道题均存在待修 Bug）
mini-agent eval --suite benchmarks/python_bugs --dry-run

# 2) 按档位跑自动化评测（支持 baseline | no_compact | no_skills | full，可用 --limit 控制题数）
mini-agent eval --suite benchmarks/python_bugs --profile baseline
mini-agent eval --suite benchmarks/python_bugs --profile full

# 3) 自动汇总多组评测结果，生成标准 Markdown 消融实验对比报表
mini-agent report --results-dir eval_results --output eval_results/ablation_report.md
```

## 实测消融实验结果（Ablation Study）

在内置 `benchmarks/python_bugs`（5 类多场景 Python Bug 任务集，单题上限 12 步，外部沙箱独立 `pytest` 客观验真）上，围绕**底座模型能力**与**上下文压缩 + Skills 策略**开展实测对比（辅助摘要模型均为 `Qwen/Qwen2.5-7B-Instruct`）：

| 底座主模型 | 配置档位 | 任务通过率 | 工具成功率 | 平均步数 | 平均耗时 | 平均 Prompt Tokens | 平均总 Tokens | Token 相对变化 | 压缩次数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-7B-Instruct` | `baseline` | 0/5 (0.0%) | 51.0% | 9.2 | 74.77s | 24,467 | 25,863 | 基准 | 0 |
| `Qwen/Qwen2.5-7B-Instruct` | `full` | **1/5 (20.0%)** | **64.8%** | 9.6 | **71.41s** | 26,760 | 29,226 | +13.0% *(注1)* | 10 |
| `deepseek-ai/DeepSeek-V3` | `baseline` | 3/5 (60.0%) | 62.7% | 11.2 | 65.64s | 32,099 | 33,387 | 基准 | 0 |
| `deepseek-ai/DeepSeek-V3` | `full` | **4/5 (80.0%)** | **63.5%** | **11.0** | **60.27s** | **29,570** | **30,981** | **-7.2%** *(Prompt -7.9%)* | 21 |

**关键实验洞察**：
1. **全维度正收益**：在 `DeepSeek-V3` 上启用分层上下文压缩与 Skills 渐进式加载后，任务通过率由 **60% 提升至 80%（+20 pp）**，平均耗时降低 **8.2%**，计入 21 次轻量模型摘要开销后平均总 Token 仍净降 **7.2%**（如 `02_lru_cache_eviction` 由 12 步熔断失败/44,868 Tokens 改善为 10 步通过/30,219 Tokens，单题降本 **32.6%**）。
2. **早停偏差与客观验真（注 1）**：`Qwen2.5-7B` 的 `baseline` 在部分题目中仅走 3~7 步即产生幻觉提前放弃（被外部独立 `pytest` 拦截判 `test_still_failing`），拉低了基线平均 Token；同维度单题（如 `03_rate_limiter_window`）开启 `full` 后由 12 步失败转为 6 步通过，Token 下降 **54.1%**。
3. **大小模型分级路由**：强推理主模型（`DeepSeek-V3`）负责规划与代码修复 + 轻量模型（`Qwen2.5-7B`）负责上下文压缩，在效果（80% vs 20%）与成本之间取得了显著优势。

## 版本演进

- **v0.1.0（Phase 1）**：核心 ReAct 循环、5 大原子工具、路径安全边界、JSONL Trace 落盘与演示仓库。
- **v0.2.0（Phase 2）**：AST 代码大纲、AST+BM25/向量 RRF 混合检索、分层上下文压缩（旧输出折叠 + 轻量模型滑动摘要）、声明式 Skills 渐进式加载、单步超时与无效编辑拦截。
- **v0.3.0（Phase 3）**：内置 5 场景 Python Bug 基准集、临时沙箱隔离 Eval 评测引擎、独立 Pytest 客观验真、Badcase 归因与 Markdown 消融对比报表生成。
