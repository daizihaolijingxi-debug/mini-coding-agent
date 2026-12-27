# Mini Coding Agent

面向 Python 代码仓的轻量级自主缺陷修复与需求交付 Agent。核心编排状态机、AST 代码检索、分层上下文工程、声明式 Skills 与全链路轨迹观测均采用零重型框架依赖的模块化 Python 实现。

## 核心架构

```text
mini-coding-agent/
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
    │   ├── builtin.py              # list_files / read_file / search_code / edit_file(含预览与无效拦截) / run_command
    │   └── ast_tools.py            # AST 代码骨架大纲抽取（get_code_outline）
    ├── rag/
    │   └── retriever.py            # AST 语义切分 + BM25/向量 RRF 混合召回（search_code_hybrid）
    ├── skills/
    │   └── manager.py              # Markdown Skills 渐进式披露与 load_skill 工具
    └── cli.py                      # Rich 彩色终端入口（支持消融实验开关）
```

## 快速开始

### 1. 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. 配置模型 API Key

复制 `.env.example` 为 `.env`，填入你的 OpenAI 兼容平台（如硅基流动）`OPENAI_API_KEY`：

```powershell
Copy-Item .env.example .env
```

### 3. 运行离线单元测试（零 API 消耗）

```powershell
pytest tests -v
```

### 4. 启动 Agent 自动定位并修复内置演示仓库 Bug

```powershell
mini-agent solve --repo examples/demo_buggy_repo --task "运行 pytest 定位并修复代码中的 Bug，直到所有测试通过。"
```

支持通过 `--no-context-compact` 和 `--no-skills` 参数进行消融对比实验。运行结束后可在 `traces/` 目录下查看完整 JSONL 执行轨迹与 Token 账单。

## 迭代路线

- **v0.1.0（Phase 1）**：核心 ReAct 循环、5 大原子工具、路径安全边界、JSONL Trace 落盘与演示仓库。
- **v0.2.0（Phase 2）**：AST 大纲抽取、AST+BM25/向量 RRF 混合检索、分层上下文压缩（旧输出折叠 + 轻量模型滑动摘要）、声明式 Skills 渐进式加载、单步超时与无效编辑拦截。
- **v0.3.0（Phase 3，规划中）**：多任务自动化 Eval 评测框架与消融对比报表生成。
