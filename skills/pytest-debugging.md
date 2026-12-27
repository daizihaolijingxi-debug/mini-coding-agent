---
name: pytest-debugging
description: Pytest 失败日志快速解析、定向单测执行与断言差异排查规范
---
# Pytest 排障规范

1. **高效命令**：优先使用 `pytest -q --tb=short` 获取精简 Traceback，避免冗长日志撑爆上下文窗口。
2. **定向复现**：若测试套件很大，先使用 `pytest path/to/test.py -k "test_name" -vv` 精准定位单个失败用例；修复后再运行全量 `pytest -q` 验收。
3. **断言归因**：重点对比 `AssertionError` 中的 `actual == expected` 及 `where ...` 展开值，直接反推是哪个分支算错了中间变量，禁止只靠猜测反复试错。
4. **严禁改坏测试**：除非任务明确要求修改测试用例，否则禁止通过修改或删除 `tests/` 中的断言来“伪造通过”。
