# SpecAudit-Agent 五道质量关卡

## 模块一 · 测试工程目录

```text
.
├── pyproject.toml              # 开发依赖，Ruff、mypy、pytest 和覆盖率配置
├── QUALITY_GATES.md             # 静态预审、运行方法和验收标准
├── scripts/
│   └── quality_gates.sh        # 一键执行，任一关失败即返回非零状态
└── tests/
    ├── conftest.py             # 阻断真实网络，模拟 SQLite、图检查点和工具执行边界
    ├── test_smoke.py           # LangGraph 公开入口到报告发布的冒烟验证
    ├── test_unit.py            # 参数、解析、清洗、度量和适配器单测
    ├── test_guardrails.py       # 熔断、容错、错误反馈与 Zero-Tool 轨迹
    ├── test_regression.py      # 参数化回放，校验输出、脚本路径和审计日志
    ├── golden_cases.json       # 可追加的版本化黄金案例
    └── test_p0.py、test_p1.py、test_p2a.py、test_full_pipeline.py
                                # 原有业务、运行时隔离和流程验收
```

全部用例共享离线设置。测试收集时隔离项目 `.env`，运行时使用 `unittest.mock` 和 `httpx.MockTransport`。真实 HTTP 传输、socket 连接、DNS 和监听请求会让测试失败。SQLite 的连接、查询和写入通过内存 Mock 驱动，LangGraph 检查点使用内存实现。Workbench 的 HTTP 处理器通过内存 socket 执行。既有沙箱测试会运行本地固定脚本来验证进程隔离，并使用模拟 Docker 调用。文件型快照、报告和审计日志写入 pytest 临时目录。

## 模块二 · 第 1 关 静态检查与预审

Ruff 检查生产代码和测试的未使用导入与变量、导入顺序、主要语法错误和常见缺陷。mypy 在 `core/`、`scripts/` 和 `workbench/` 启用严格模式与不可达分支检查。

| 位置 | 预审发现 | 处理 |
| --- | --- | --- |
| `core/graph.py`、`core/runner_subagent.py` 等 | 未使用导入触发 Ruff `F401`，导入顺序触发 `I001` | 清理导入并统一排序 |
| `core/collector.py`、`core/rag.py` | `zip()` 静默截断，采集结果可能少于已准备的目标 | 启用严格配对，采集数据条数异常时在数据库写入前失败 |
| `core/env.py`、`core/search.py` | 可能为 `None` 的环境配置参与字符串操作 | 先应用默认值 |
| `core/extractor.py`、`core/intent.py`、`core/verifier.py` | 异构字典解包和宽泛的 `str` 无法证明符合字段类型 | 显式构造字段，使用业务场景与核验状态的字面量类型 |
| `core/runner_subagent.py` | 连接异常可逃逸，进程超时可能接收字节输出，JSON 数组、标量或 `null` 可能被误接受 | 对超时立即熔断，对连接和格式错误生成固定反馈，只有 JSON 对象可作为结构化结果 |
| `core/auditor_subagent.py` | 复算输出缺失 `recomputed` 或类型错误时可抛异常 | 使用明确的审计失败结果 |
| `core/llm.py`、`core/search.py` | 提取器可能把数组里的对象当顶层结果，URL 权威域名原先靠拆分 `netloc` 判断 | 验证顶层类型和模型工具响应，按标准 URL 主机名判断域 |
| `scripts/run_full_pipeline.py` | CLI 中的中断循环依赖人工输入，预算适用于工具执行而非人工等待 | 若把交互 CLI 用在无人值守任务，入口应另设非交互模式或总时限 |
| `core/llm.py`、`core/graph.py` | 配置了非数字的 LLM 超时时可能在初始化时报错，澄清恢复缺少必填字段时仍可能构造失败 | 后续可在配置加载时校验超时，在图推进前校验并重新请求缺失的澄清字段 |

## 模块三 · 第 2 关 冒烟测试

`tests/test_smoke.py` 调用生产入口 `build_specaudit_graph().invoke()`，以两款手机版本的首发价和 LTPO 比较跑完整流程。用 Mock 提供模型响应、HTML 和计算工具输出，通过真实的计划审批与人工复核路由，校验已发布 JSON、HTML、价差 500 元、LTPO 样本比 2/2，以及模型和工具调用顺序。

## 模块四 · 第 3 关 单元测试

`tests/test_unit.py` 联同原有 P0、P1、P2a 与全流程断言覆盖意图解析、模板插值、模型解析、页面清洗、证据抽取、计算、搜索、Runner、审核和工作流边界。按函数输入契约验收 `None`、空白、空数组、空对象、长文本、大整数、无字段、类型错误和上游异常。覆盖率门槛为 `core/` 的语句和分支合计至少 80%，包含所有核心模块。

## 模块五 · 第 4 关 Agent 护栏与轨迹

| 场景 | 必须满足 |
| --- | --- |
| 生成器持续要求重跑 | Runner 的 `max_tool_calls_per_subagent` 为 0、1、4、12 时，生成器与真实工具替身均精确调用相应次数。结果为 `succeeded=false`、`stop_reason=max_tool_calls_per_subagent` |
| 原生工具请求 | OpenAI、Gemini 响应请求工具时被 Zero-Tool 客户端拒绝。提交非空 `tools` 在 HTTP 边界之前失败 |
| 工具超时 | `TimeoutError` 或 `subprocess.TimeoutExpired` 后恰好调用一次，返回退出码 124 和 `non_retryable_error` |
| 连接或格式异常 | `ConnectionError`、乱码、残缺 JSON、数组和 `null` 进入受控失败或修复。修复反馈和日志中的错误摘要使用固定消息 |
| 同一错误持续重复 | 达到 `max_repeat_same_error` 后返回结构化失败 |
| 测试进程异常阻塞 | 每个 pytest 用例有 10 秒超时，超时判失败 |

## 模块六 · 第 5 关 回归和黄金数据

`golden_cases.json` 的三个案例对应官方价差一次成功、JSON 损坏后第二次成功，以及用尽预算的边界降级。新增回归时，复制一条案例并设置唯一 `id`。用 `steps` 记录脚本生成与工具响应，用 `expected` 固定结构化结果、执行顺序、修复反馈和日志。每条记录自动成为一个 `pytest.mark.parametrize` 用例。

## 模块七 · 一键验收

首次安装依赖时在项目根目录运行以下命令。有本地 wheel 仓库时，可在安装命令加上 `--no-index --find-links /path/to/wheels`。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r pyproject.toml --extra dev
```

依赖已就绪时直接运行，执行期间无需联网。

```bash
bash scripts/quality_gates.sh
```

| 关卡 | 终端绿灯 |
| --- | --- |
| 1 静态检查 | Ruff 输出 `All checks passed!`，mypy 输出 `Success: no issues found` |
| 2 冒烟 | `tests/test_smoke.py` 全部通过 |
| 3 单元 | `tests/test_unit.py` 与既有套件全部通过，`TOTAL` ≥ 80.00% |
| 4 护栏 | `tests/test_guardrails.py` 全部通过，预算、故障反馈和调用顺序断言都成立 |
| 5 回归 | `tests/test_regression.py` 的三个黄金案例全部通过 |
| 最终 | 退出码为 0，最后显示 `PASS \| 五道质量关卡全部通过` |

这套离线关卡验证应用逻辑与边界契约。真实模型输出和服务质量、SQLite 方言与事务行为，以及 Docker 守护进程的实机兼容性需要独立的集成验收。
