# Mini Coding Agent

面向 Python 代码仓的轻量级自主需求交付与 Bug 修复 Agent。核心编排循环、工具注册、上下文截断与轨迹追踪均采用纯 Python 手写实现，无黑盒重型框架依赖。

## 架构概览

```text
src/mini_agent/
├── config.py        # 配置加载与路径安全边界校验
├── llm.py           # OpenAI 兼容模型封装（重试、Token 统计、工具调用解析）
├── tracer.py        # 全链路 JSONL 执行轨迹落盘
├── tools/
│   ├── base.py      # 工具抽象基类与注册中心
│   └── builtin.py   # 原子工具（list_files / read_file / search_code / edit_file / run_command）
├── agent/
│   └── runner.py    # 核心 ReAct/自修复循环、最大步数熔断与死循环检测
└── cli.py           # Rich 彩色终端交互入口
```

## 快速开始

### 1. 安装依赖

```powershell
# 推荐使用虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. 配置硅基流动 API Key

复制 `.env.example` 为 `.env`，填入你的 `OPENAI_API_KEY`：

```powershell
Copy-Item .env.example .env
```

### 3. 运行内置演示仓库测试（先看失败的 Bug）

```powershell
pytest examples/demo_buggy_repo/tests
```

### 4. 启动 Agent 自动定位并修复 Bug

```powershell
mini-agent solve --repo examples/demo_buggy_repo --task "运行 pytest 查看失败的测试用例，定位并修复代码中的 Bug，直到所有测试通过。"
```

运行结束后，可在 `traces/` 目录下查看本次执行的完整 JSONL 轨迹与 Token 消耗统计。
