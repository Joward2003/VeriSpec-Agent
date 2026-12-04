# SpecAudit-Agent

面向产品经理（PM）与市场研究人员（MI）的**可审计智能手机竞品研究与决策 Agent 系统**。系统严格围绕本品业务场景，打通“**自然语言意图识别与改写 → 权威信源白名单检索 → 沙箱隔离采集与确定性底稿计算 → L1/L2 双层审核与局部重写 → 离线/在线双模工作台人工审阅（L3）**”全链路，从工程层杜绝幻觉数字、错引原文、跨口径混淆与内部资料泄密。

---

## 核心架构与七大工程防线

1. **防线 1 · 单文件离线 `srcdoc` 工作台（[workbench/template.html](workbench/template.html)、[workbench/exporter.py](workbench/exporter.py)）**：零外部 CDN 依赖，双击离线打开；左侧交互式审阅每条结论并联动行动建议级联状态，右侧通过 `<iframe sandbox="allow-same-origin">` + `TreeWalker` + `CSS.highlights` 高亮原文快照，并支持导出与回导 `audit_trail.json`。
2. **防线 2 & 3 · `Zero-Tool` 与随机定界防注入（[core/extractor.py](core/extractor.py)、[core/llm.py](core/llm.py)）**：不可信网页与用户输入一律注入 `<untrusted_data_{nonce}>` 定界符并调用禁用工具（`tools=None`）的结构化 JSON 客户端。
3. **防线 4 · 不透明短 ID 隔离（`src_001` / `ws_xxx`）**：模型在摘要阶段只接触短 ID，由 Python 确定性回查原句与完整 `CalculationWorksheet` 底稿。
4. **防线 5 · 单通道强制汇流与级联门禁（[core/graph.py](core/graph.py)、[core/verifier.py](core/verifier.py)）**：`synthesizer` 唯一出口必须流经 `verifier`（先 L1 Python 硬校验，通过后进入隔离上下文的 L2 `IndependentAuditorSubagent`），未批准或依赖未通过的 `ActionRecommendation` 无法发布。
5. **防线 6 · SWE-agent 式错误上限与独立沙箱执行（[core/env.py](core/env.py)、[core/runner_subagent.py](core/runner_subagent.py)）**：支持 `local` / `sandbox`（PEP-578 Audit Hook） / `docker` 三种隔离后端；脚本异常受连续错 3 次、同错 2 次、总调用 12 次熔断保护。
6. **防线 7 · 版本指纹防覆盖与受众权限硬隔离**：`audit_trail.json` 强绑定草稿 SHA-256（`report_content_sha256`），旧版回导自动拒绝；`external_demo` 模式从 JSON、HTML 工作台、`brief.constraints`、`analysis_gaps` 与 `report_sections` 中全量剥离 `internal_only` 内容。

---

## 项目目录结构

```text
SpecAudit-Agent/
├── .env.example                 # LLM / 搜索 / 沙箱后端环境变量模板
├── langgraph.json               # LangGraph Studio / Server 标准入口配置
├── pyproject.toml               # 依赖、Ruff、strict mypy、pytest 与覆盖率配置
├── QUALITY_GATES.md             # 五道离线质量关卡说明与预审台账
├── configs/
│   ├── prompts.yaml             # SWE-agent 风格双花括号 {{var}} 多阶段提示词模板
│   ├── authoritative_sources.yaml # Tier-1/2 权威手机信源白名单与离线快照库
│   ├── categories.yaml          # 智能手机标准字段与多变量归因禁用契约
│   └── budgets.yaml             # 补证(1)/重写(2)与 Runner 熔断预算配置
├── core/                        # 核心工作流、沙箱、检索、计算、合成与校验引擎
├── workbench/
│   ├── template.html            # 双栏离线审阅与 srcdoc 原文高亮工作台模板
│   ├── exporter.py              # 离线打包与 audit_trail.json 版本校验回导发布
│   ├── protocol_adapter.py      # 对齐 LangGraph interrupt/resume 的在线协议适配器
│   └── server.py                # ThreadingHTTPServer 交互式澄清弹窗与协议服务
├── eval/
│   ├── gold_dataset.json        # 三大业务场景 + 八类边界压力冻结评测集
│   └── run_ablation.py          # 全离线 G0→G3 消融实验与压力测试脚本
├── demo_bundle/
│   └── demo_audit_report.html   # 纯 public 数据生成的独立离线演示报告
├── scripts/
│   ├── quality_gates.sh         # 五道质量关卡一键验收脚本
│   └── run_full_pipeline.py     # CLI / Web UI / 审阅回导 / 三场景对比统一入口
└── tests/                       # 全量离线自动化测试套件（120+ 用例）
```

---

## 环境安装与快速启动

```bash
# 1. 创建环境并安装依赖（Python 3.12）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r pyproject.toml --extra dev

# 2. 运行自动闭环演示（全离线可运行，生成 JSON + 离线工作台 HTML）
.venv/bin/python -m scripts.run_full_pipeline --auto \
  --request "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑"

# 3. 同组三款旗舰跨三类业务场景对照（功能上线 / 新机立项 / 上市后复盘）
.venv/bin/python -m scripts.run_full_pipeline --compare-scenarios

# 4. 启动本地交互式澄清弹窗 Web 工作台
.venv/bin/python -m scripts.run_full_pipeline --web --port 8765

# 5. 将离线 HTML 导出的 audit_trail.json 回导到对应运行目录完成版本校验与发布
.venv/bin/python -m scripts.run_full_pipeline \
  --run-dir data/runs/<run_id> \
  --import-audit-trail /path/to/audit_trail.json
```

> 若需接入真实在线模型与搜索，复制 `.env.example` 为 `.env` 并填写 `OPENAI_API_KEY` / `GEMINI_API_KEY` 以及可选的 `TAVILY_API_KEY` / `SERPER_API_KEY`。未配置 Key 时系统自动使用 [configs/authoritative_sources.yaml](configs/authoritative_sources.yaml) 中的离线权威快照与确定性回退逻辑。

---

## 质量关卡与 G0→G3 消融评测实测

执行全离线五道质量关卡：

```bash
bash scripts/quality_gates.sh
```

执行冻结评测集与 G0→G3 自动化消融实验：

```bash
.venv/bin/python -m eval.run_ablation
```

### G0→G3 消融实验实测对照表（Dataset v2.1 / sha:88feb7e91270dcda）

> 说明：介入前各组指标（含数值准确率、引文有效率、边界漏放、问题覆盖率与范围内补证命中）均在冻结环境与离线快照上实测产生；人工复核阶段耗时标为 `待人工试点实测`（尚待真人 MI/PM 独立试点计时）。

| 实验组 | 介入前数值正确率 | 介入前引文有效率 | 介入前边界漏放 (FN) | 业务问题覆盖率 | 范围内补证命中 | 复核耗时 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G0**（无底稿/无门禁基线） | 6/8 (75.0%) | 9/9 (100.0%) | 11/11 | 9/14 (64.3%) | 0/1 | 待人工试点实测 |
| **G1**（固定单场景模板+L1门禁） | 6/8 (75.0%) | 12/12 (100.0%) | 1/11 | 12/14 (85.7%) | 0/1 | 待人工试点实测 |
| **G2**（多场景规划+L2，无RAG补证） | 8/8 (100.0%) | 14/14 (100.0%) | 0/11 | 14/14 (100.0%) | 0/1 | 待人工试点实测 |
| **G3**（完整版：多场景+RAG补证+三层核验） | 8/8 (100.0%) | 14/14 (100.0%) | 0/11 | 14/14 (100.0%) | 1/1 | 待人工试点实测 |

### 标准 LangGraph Agent Protocol 端点（`--web` 服务内置）

`workbench/server.py` 除内置澄清弹窗交互界面外，同时提供兼容标准 LangGraph SDK（`langgraph_sdk`）的线程与运行端点：
- `GET /ok`、`GET /info`、`POST /assistants/search`
- `POST /threads`、`GET /threads/{thread_id}`、`GET /threads/{thread_id}/state`
- `POST /threads/{thread_id}/runs/wait`、`POST /threads/{thread_id}/runs/stream`（SSE）
