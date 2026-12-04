# SpecAudit-Agent 竞品研究与可审计决策执行方案 v2.1

> **版本定位**：v2.1 在 v2.0 确立的“**以本品业务场景为中心、可控研究自由度、强口径边界**”基础上，正式合并工程实现细节（`srcdoc` 离线高亮、`Zero-Tool` + 定界防注入、不透明 ID 隔离、Pydantic 数据契约与目录结构），确立**独立执行环境层（Environment & Sandbox Layer）**、**双模工作台解耦架构**、**双角色 Sub-agent 隔离（沙箱执行 Sub-agent + 独立审查 Sub-agent）**、**出口强制汇流 Verifier 门禁**以及**SWE-agent 式错误上限与成对 Error Memory 机制**，作为立项评审与研发排期的统一基准文档。

---

## 一、 产品定位与首期边界

面向负责具体产品或产品线的**产品经理（PM）**与**市场研究人员（MI）**。研究从**本品**的一项具体业务工作出发，最终交付一份可直接用于**功能上线评审、新产品立项讨论或产品复盘会议**的竞品研究报告。报告必须讲清楚五件事：**本品处境、对照对象、关键差异、证据边界、下一步行动**。

### 首期边界（Phase 1）
- **品类与对照规模**：聚焦智能手机单一品类；默认选 **3–5 款外部 SKU**，可按具体问题缩小范围或补充 1 个专项标杆。
- **本品形态**：可以是**在售机型**、**待上线的功能方案**，或**拟立项的产品概念**。
- **数据来源与权限**：支持用户主动提供的内部材料、厂商公开材料、可用且获授权的市场数据、实测报告与评论快照（严格按权限标签分级管控，禁止内部材料误入对外包）。
- **环境与交互解耦**：编排引擎与工具执行环境通过标准沙箱/工作区接口隔离（保证单次任务环境独立与评测可复现）；交付交互支持**单文件离线 HTML 审阅**，同时通过 LangGraph 标准协议预留**LangChain 官方开源工作台**（如 LangGraph Studio / Open Agent Platform 等）的平滑接入能力。
- **编排与校验原则**：首期采用单一主研究工作流（LangGraph）配合“沙箱执行 Sub-agent + 独立审查 Sub-agent”双极隔离角色（不扩展多智能体复杂网状拓扑），严禁 LLM 绕过 Python 确定性校验直接修改全局状态或发布报告。

---

## 二、 研究起点与三大业务场景

研究简报（Brief）通过自然语言输入，记录：**本品/产品线、业务场景、目标人群与市场、已有材料、待形成的业务判断、报告读者、已知约束**。系统先提取已有信息，对可逆细节采用明示的暂定口径；**仅当缺失信息会实质改变选品或最终判断时才向用户追问**（例如复盘中“表现不佳”究竟指销量、激活还是留存）。

| 业务场景 | 本品基准（输入） | 核心要回答的问题 | 预期商业产出 |
| :--- | :--- | :--- | :--- |
| **功能上线** | 拟上线方案、目标用户、首版约束 | 目标场景下竞品做到哪一步？本品有哪些影响上线的差距？ | 首版范围、功能优先级、验收测试场景与待补测项 |
| **新产品立项** | 产品概念、目标价位、目标人群与资源约束 | 用户现在用什么替代？本品的差异对谁有价值？需要验证哪些假设？ | 机会与风险评估、备选定位、立项条件及低成本验证计划 |
| **产品复盘** | 原定目标、实际表现、上市时间线 | 偏差发生在哪个阶段？同期竞争变化能解释多少？还有哪些内部因素？ | 可确认的外部变化、候选解释、所需内部数据及后续动作 |

> **场景组合规则**：允许场景组合（如复盘服务下一代立项）。规划阶段必须锁定 1 个**主目的**，次要目的降级为子问题；当现有资料仅够梳理竞争格局时，允许产出阶段性的格局概览，不强行输出深度归因。

---

## 三、 端到端工作流与可控研究自由度

### 3.1 六步端到端工作流

| 步骤 | 执行主体与方式 | 交付给下一步的产物 |
| :--- | :--- | :--- |
| **1. 理解业务意图** | LLM 从本品、工作阶段与报告受众出发，用一句话重述本次要形成的商业判断。 | 结构化研究简报、待确认暂定假设 |
| **2. 选择竞品** | LLM 检索候选机型基础信息，按购买替代、旗舰定位、专项能力或代际升级筛选对照；锁定具体地区与 SKU，为每款给出入选理由。 | 本品基准、候选 SKU 清单、各竞品可比维度矩阵 |
| **3. 梳理框架 & 断点确认** | 将目标拆成少量可回答的子问题，逐项明确比较条件、指标口径、证据需求与缺参处理规则；**在 `[interrupt() #1]` 一次性向负责人展示计划**，允许增删竞品/维度后确认执行。 | 已确认的研究计划（`plan_version`）、授权数据源范围、时间与调用预算 |
| **4. 收集与整理** | 依计划抓取快照并记录时间、版本、来源、权限与完整性；LLM（Zero-Tool）抽取参数与评论主题，Python 执行单位换算、去重与确定性计算。 | 标准化参数对照表、带定位引文、计算底稿、数据缺口清单 |
| **5. 横向分析与局部补证** | 按子问题逐款比较。LLM 寻找信号、解释差异、主动检索反例；证据不足时在剩余预算内发起局部补证。 | 有依据的发现、备选解释、待验证假设、计划变更记录 |
| **6. 成稿、核验与审阅归档** | 围绕本品目的生成带引用的报告与建议；经过 Level 1/2 校验（失败结论局部重写）后导出离线工作台；**在 `[interrupt() #2]` 完成人工 Level 3 复核与发布**。 | 通过发布门禁的报告、`audit_trail.json`、下一步行动清单 |

### 3.2 给 LLM 的研究自由度与边界控制

模型可以自主选择分析方法（定价梯度、配置倾向、宣传与口碑落差、Kano 初步假设等均可按需选用），也可以调整章节顺应读者，并允许提出 1 个“原计划遗漏但会改变本品判断”的新问题。但所有自由度受以下硬边界约束：

| 情形 | 模型被授予的权限 | 系统确定性控制与记录 |
| :--- | :--- | :--- |
| **已确认范围内出现新线索** | 可重组子维度、检索反例、在预算内补取同范围材料、舍弃无信息量的比较项 | 自动记录触发线索、影响的子问题、新增来源及预算消耗；保留原计划版本快照 |
| **新线索超出原范围/预算** | 不可擅自越界；可阐述增量价值、代价及“不扩展时的结论边界” | 触发计划变更请求交负责人审批；同时完成原范围内仍可推进的分析 |
| **缺少证据或多种解释并存** | 可写明推断、反例与低成本验证方法，或明确判断“暂无法定论” | 系统强制分离标注“可核验事实”与“待验证推断”，保留未决事项清单 |
| **涉及取数、计算、状态变更与发布** | 仅可生成请求或待核验草稿 | Python 负责工具调用、数值计算、状态落盘与发布门禁；审阅由工作台流程记录 |

> **双计数器独立限流**：每次运行硬性配置时长、调用量与补证预算（首期试点默认每个关键子问题**最多补证 1 轮**）。**“补证（寻找新证据）”与“重写（修正已有结论表述，上限 2 次）”分开计数**；到达预算或时间上限时停止扩展，直接交付现有证据与明确缺口。

**示例（功能上线场景）**：团队拟上线“长焦人像”功能，原计划只比焦段、成片画质与启动速度。模型在评论中发现多条“室内拍儿童人物糊片”反馈，可在原预算内新增“室内移动人像”子问题并检索同机型相反反馈；若缺少可控对比样张，报告不瞎排名，而是输出“建议补充室内移动主体实测”，并注明评论样本来源与边界。

---

## 四、 业务分析与证据口径红线

所有报告产出必须满足以下五项口径契约，从源头杜绝“数字算对、引文找对、但商业判断不成立”：

1. **定价与销量**：必须锁定**同地区、同时点、同渠道、同存储容量版本**比较价格，并标明**首发价 / 日常价 / 促销价**。市场表现须标注销量或出货量主体（单机型 vs 品牌）、地区与时间窗——**仅有品牌季度出货量时只写品牌背景，单机型首月销量必须保留缺失 (`N/A`)**。
2. **规格与体验**：必须标注版本、单位与测试条件。官方规格仅支撑“配置事实”，标准化实测才支撑“场景体验”。**多个配置同时变化时（如 `12+256G → 16+512G`）仅允许报告版本总价差，严禁将全部溢价归因于单一硬件（如存储）**。无法确认单位约定时保留原值不强行换算。
3. **评论与宣传落差（KSP vs VOC）**：
   - 评论分析必须记录**来源平台、采样时间窗（如上市首月 30 天）、去重规则（如同账号/同文本去重）、有效样本总数（分母）与使用场景**。
   - **区分“例证”与“高频”**：检索命中的少数原声只能作例证（“有用户报告”）；只有具备明确样本分母和去重规则时才可计算提及率。
   - **对齐卖点与使用条件**：核查“宣传与口碑落差”须确保抱怨发生在卖点对应场景下（如“开启高刷玩游戏发热掉帧” vs 孤立提及“发热”），并同步检索相反反馈（好评/正常样本）。
4. **推断与因果**：
   - **小样本边界**：3–5 款入选机型只支持样本内对比（如“本次对比的 3 款中有 2 款支持”），禁止外推为行业普及率。
   - **Kano 分类假设**：结合样本配置占比与口碑提及率形成的 Kano 分类，强制附加免责声明（“该分类为基于现有样本的初步假设，需后续定量用户调研验证”）。
   - **禁止反推 BOM**：无拆机成本底稿时，用“同价位核心参数配置倾斜分析”替代“BOM 成本反推”。
   - **复盘因果谨慎**：销量波动可与调价、缺货、渠道事件做时间对齐，但须列出替代解释及尚缺的内部数据。
5. **资料权限与报告结构**：
   - 严格标记每份证据的可用范围（`public` / `licensed` / `internal_only`）；对外演示包由程序硬性过滤 `internal_only` 数据。
   - 正文按“**本品要处理哪件事 → 比较了谁 → 发现什么 → 对本品有何影响 → 下一步做什么**”组织；重点发现须写清比较对象、场景、证据与边界；行动建议写清预期收益、取舍与验证条件；完整对照矩阵、底稿、未决问题与审阅记录收入附录。

---

## 五、 五层解耦架构、七大工程防线与核心数据契约

### 5.1 五层解耦系统架构（环境独立 & 双角色 Sub-agent 隔离）

为保证运行环境独立、防止上下文污染与自审放水，并支持后续平滑接入 LangChain 官方开源工作台生态，系统显式拆分出**执行环境与沙箱层（Environment & Sandbox Layer）**，对**代码/命令行执行**与**软性语义审查**采用独立 Sub-agent 隔离，并在状态图出口实施强制汇流门禁：

```mermaid
flowchart TB
    subgraph L1["1. 交互与工作台适配层 (Interaction & Workbench Adapter)"]
        UI1["离线模式: 单文件 srcdoc 双栏工作台 (断网交付/批注导回)"]
        UI2["在线模式: LangGraph Server / 官方开源工作台对接 (Studio / Open Agent Platform)"]
    end

    subgraph L2["2. Agent 编排层 (LangGraph + Checkpointer)"]
        P["Planner (意图识别 & 选品拆解)"] -- "Python契约校验" --> I1["[interrupt() #1] 计划确认"]
        I1 --> C["Collector -> 沙箱执行 Sub-agent (CLI/抓取/清洗)"]
        C -- "Python契约校验(SHA-256/Schema)" --> A["Analyst -> 沙箱执行 Sub-agent (底稿计算/RAG)"]
        A -- "Python契约校验(底稿ID/分母)" --> S["Synthesizer (生成 Claim 与 Recommendation)"]
        S -- "所有出口边强制汇流" --> V1["Verifier L1: 纯Python硬校验 (毫秒级前置拦截)"]
        V1 -- "硬校验失败且重试 < 2" --> S
        V1 -- "硬校验通过" --> V2["Verifier L2: 独立审查 Sub-agent (隔离上下文)"]
        V2 -- "审计不通过且重试 < 2" --> S
        V2 -- "通过或达上限标记待决" --> EXP["Exporter (唯一出口: 版本绑定 & 权限过滤)"]
        EXP --> I2["[interrupt() #2] Level 3 人工复核与发布门禁"]
    end

    subgraph L3["3. 确定性工具与契约层 (Deterministic Logic & Gates)"]
        T1["Zero-Tool + 随机定界结构化抽取 (extractor.py)"]
        T2["Python 量化底稿计算器 (calculator.py)"]
        T3["中间契约检查 + L1 硬校验 + 建议级联发布门禁 (verifier.py)"]
        T4["权限过滤 & srcdoc 打包导出器 (exporter.py)"]
    end

    subgraph L4["4. 独立执行环境层 (Environment & Sandbox Layer)"]
        E1["EnvironmentBackend 统一抽象 (LocalIsolatedEnv / Docker / OpenSandbox / E2B)"]
        E2["Per-Run 隔离工作区 (/runs/run_id/) & 只读内部文档挂载"]
        E3["Playwright 独立浏览器容器 / 受控网络白名单 & 限流"]
        E4["沙箱脚本执行器 (供执行/审查 Sub-agent 隔离运行 Python/CLI)"]
    end

    subgraph L5["5. 数据与证据层 (Data & Evidence Layer)"]
        D1[("SQLite (运行状态 / 计划版本 / 规格 / 底稿 / Claims / 错误日志)")]
        D2[("本地向量 + BM25 混合索引 (按 run_id 隔离)")]
        D3["净化 HTML 快照 & 纯文本流 (按 SHA-256 管理)"]
        D4["evidence_registry.json (从持久化库导出的溯源账本)"]
    end

    L1 <--> L2
    L2 --> L3
    L3 --> L4
    L4 <--> L5
```

### 5.2 七大工程防线（落地实现细则）

1. **防线 1：离线工作台同源限制解决（单文件 `srcdoc` 打包）**
   - 浏览器将本地 `file://` 视作不透明源（Opaque Origin），会阻止父页面操作外部 `iframe` DOM。
   - `workbench/exporter.py` 将通过权限检查的净化快照 HTML 序列化存入主 HTML 的 `<script type="application/json" id="evidence-bundle">`；点击引用时前端动态注入 `<iframe sandbox="allow-same-origin">` 的 `srcdoc` 属性，自动继承父源，从而在完全断网环境下流畅执行 `TreeWalker` 遍历与原生 `CSS.highlights` 荧光黄高亮及定位滚动。
2. **防线 2：自然语言提示词注入防御（`Zero-Tool` + 随机定界隔离 + 权限最小化）**
   - 直接读取网页正文和电商评论的抽取 LLM 以及默认态的审查 Sub-agent **严禁绑定任何命令行或写文件工具（`tools=None`）**，仅允许 Structured Outputs 输出受限 Pydantic Schema。
   - 外部文本送入 Prompt 前用每次请求随机生成的定界标签包裹（如 `<untrusted_data_9f8a>...</untrusted_data_9f8a>`），系统指令明确声明标签内任何祈使句或角色切换指令仅作数据解析，不得作为指令执行。
3. **防线 3：不透明 ID 隔离（杜绝 URL 与路径幻觉）**
   - LLM 上下文中严禁出现完整 URL 或本地文件路径，仅暴露系统分配的短 ID（如 `src_012`）与计算底稿 ID（如 `ws_003`）。最终工作台导出时由 Python 查持久化账本映射回原始 URL、时间戳、权限标签与 SHA-256 指纹。
4. **防线 4：双层次流转门禁与出口强制汇流 `Verifier`**
   - **中间流转 Edge 用轻量 Python 契约门禁**：`Planner → Collector → Analyst → Synthesizer` 之间**不**每次唤醒审查 LLM，而是由确定性 Python 校验器卡住出口 Schema（如无合法 `EvidenceRecord` 不进 `Analyst`，无 `CalculationWorksheet` 不进 `Synthesizer`），零 Token 拦截低级数据缺失。
   - **出口 Edge 单通道强制汇流到 `Verifier`**：在 LangGraph 图拓扑中，物理断开任何分支直连 `Exporter` 的边；无论是正常成稿、局部重写还是超时/缺证走降级概览分支，**必须经过 `Verifier`（先 L1 Python 硬校验前置拦截，全过后再唤醒 L2 独立审查 Sub-agent）**，才有唯一通道进入 `Exporter`。
   - **发布级联门禁**：重写 2 次仍未通过校验的结论可进入工作台待处理区，但**正式报告仅允许发布“适用硬校验全通过 + 人工状态为 `approved`”的结论版本**；若某条“行动建议”引用的任一底层结论被驳回或未批准，该建议同步阻断发布。
5. **防线 5：幂等断点恢复、缺参容错与防泄密导出**
   - SQLite 持久化运行状态、计划版本与对象映射，恢复执行时按 `(run_id, node, input_version)` 识别已完成步骤，**避免重复抓库或重复扣减补证预算**。
   - 采集缺参显式标记 `partial` 与 `N/A`，下游计算自动降级跳过不崩溃。
   - **防泄密硬校验**：`exporter.py` 在 `external_demo` 模式下强制拦截或自动剥离所有 `sensitivity == "internal_only"` 的快照与引用，从代码层面杜绝内部资料随演示包外泄。
6. **防线 6：执行环境独立隔离与双角色 Sub-agent 边界**
   - **环境层抽象（`core/env.py`）**：编排层禁止直接操作宿主机路径或启停浏览器，必须通过 `EnvironmentBackend` 接口访问独立运行环境（P0–P1 采用 `LocalIsolatedEnv` 按 `run_id` 隔离工作区；P2+ 无痛切入 Docker/`OpenSandbox`/`E2B`）。
   - **命令行与 Python 代码全部收口至「沙箱执行 Sub-agent」**：所有涉及 CLI 命令、抓取脚本或 Python 动态算术脚本的任务，统一交由沙箱执行 Sub-agent 在隔离环境内完成调试与试错，主流程仅接收最终结构化产物（`EvidenceRecord` / `CalculationWorksheet`），避免脚本调试噪声污染主图上下文。
   - **独立「审查 Sub-agent」上下文隔离（打破自审放水）**：Level 1 硬校验绝不用 Sub-agent；Level 2 软审查（语义蕴含、可比口径一致性、反例核查、验算脚本审计）交由独立上下文的审查 Sub-agent 执行，**不继承主链路生成草稿的推理历史**；如须复算验证，仅在只读沙箱中运行独立复算脚本，不共用生成者脚本和会话。
   - **工作台双模解耦（`langgraph.json` + 标准 `interrupt/resume` 契约）**：离线交付走单文件 `srcdoc` 工作台，在线调试/协作可直接对接 **LangGraph Studio** 或 **`langchain-ai/open-agent-platform`** 等官方开源工作台。
7. **防线 7：SWE-agent 式工具出错上限与成对 `Error Memory` 机制**
   - **四维熔断上限（`configs/budgets.yaml`）**：
     - 连续工具/脚本出错上限 `max_consecutive_tool_errors = 3`；
     - 相同错误指纹早停 `max_repeat_same_error = 2`（防止连续写出同款报错代码原地打转）；
     - 单 Sub-agent 总工具调用上限 `max_tool_calls_per_subagent = 12`；
     - 不可重试错误（如 403 反爬封禁、权限越界、沙箱硬超时）**不计入修复循环，直接快速失败并标记缺口**。
   - **成对 `Error Memory` 绑定回喂**：每次工具或校验失败，必须将**“出错代码/命令/结论原文（`failed_code_or_args`）”与“真实退出码 + 报错堆栈（`truncated_stderr`）”成对塞入短期记忆**，让 LLM 基于真实报错定向修复；同时对超长报错强制“保头（前 15 行）保尾（末 50 行 Traceback）截断”，Sub-agent 局部只保留最近 2 轮完整报错对（更早尝试折叠为 1 行摘要），跑通后只将干净产物带回主图，绝不污染主图记忆。

### 5.3 核心 Pydantic 数据契约（`core/schemas.py`）

```python
from typing import Literal, List, Optional, Dict, Any
from pydantic import BaseModel, Field

class ErrorTrace(BaseModel):
    """SWE-agent 式成对错误记忆单元（错码 + 真实报错绑定）"""
    attempt: int
    failed_code_or_args: str             # 出错的 Python 代码、CLI 命令或 Claim 文本
    exit_code: Optional[int] = None
    truncated_stderr: str                # 保头保尾截断后的真实报错/校验拒绝详情
    error_fingerprint: str               # 错误指纹，用于重复错误早停检测

class EvidenceRecord(BaseModel):
    evidence_id: str                     # 短 ID，如 "src_001"
    source_type: Literal["official_spec", "lab_test", "ecommerce_review", "community_post", "internal_doc"]
    sku_name: str                        # 具体地区与存储版本，如 "CN_PhoneA_12_256"
    product_version: Optional[str] = None
    published_at: Optional[str] = None   # 源内容发布/上市日期
    captured_at: str                     # ISO-8601 UTC 抓取时间戳
    original_url: str                    # 原始 URL 或内部来源标识（绝不喂给 LLM）
    sha256: str                          # 净化纯文本流 SHA-256 指纹
    snapshot_html_path: str
    plain_text_path: str
    sensitivity: Literal["public", "licensed", "internal_only"] = "public"
    capture_status: Literal["complete", "partial", "failed"] = "complete"

class EvidenceSpan(BaseModel):
    """逐条绑定的来源、原文与定位（替代容易错位的平行列表）"""
    evidence_id: str
    exact_quote: str                     # 精确原文片段
    dom_locator: str                     # 元素路径/文本偏移定位，供前端高亮滚动
    quote_verified: bool = False

class CalculationWorksheet(BaseModel):
    """计算底稿：确保每个 metric 结论可独立复算，保留沙箱脚本留痕"""
    worksheet_id: str                    # 如 "ws_001"
    metric_name: str
    comparable_conditions: Dict[str, str] # 锁死地区/时间点/渠道/价格口径
    formula: str
    unit: str
    denominator: Optional[int] = None    # 提及率/占比类指标的去重有效样本总数
    input_records: List[Dict[str, Any]]  # 含 sku_name, field, value, evidence_id
    result: Any
    script_source: Optional[str] = None  # 若由沙箱执行 Sub-agent 生成，保留最终跑通的 Python 脚本
    script_exit_code: Optional[int] = None
    attribution_note: Optional[str] = None # 如“多变量同时变化，仅报告总价差”

class AuditVerdict(BaseModel):
    """独立审查 Sub-agent (Level 2) 的结构化判决输出"""
    claim_id: str
    semantic_support: Literal["supported", "partial", "unsupported"]
    comparison_consistent: bool
    counterexample_checked: bool
    script_audit_passed: Optional[bool] = None # 对动态验算脚本的独立复核结果
    audit_notes: str
    required_fix: Optional[str] = None   # 退回重写时的定向修改指令

class VerificationStatus(BaseModel):
    # Level 1: Python 确定性校验（绝不由 LLM 填写）
    source_exists: bool = False
    quote_exact_match: bool = False
    numeric_consistent: Literal["pass", "fail", "not_applicable"] = "not_applicable"
    level1_errors: List[str] = Field(default_factory=list)

    # Level 2: 独立审查 Sub-agent 语义核验（由 Python 同步 AuditVerdict 写入）
    semantic_support: Literal["supported", "partial", "unsupported", "pending"] = "pending"
    comparison_consistent: bool = False  # 比较条件是否一致
    counterexample_checked: bool = False # 是否已检索/注明反例
    verifier_notes: Optional[str] = None

    # Level 3: 人工业务复核（离线工作台写入）
    human_review: Literal["pending", "approved", "rejected", "revision_requested"] = "pending"
    reviewer_comment: Optional[str] = None
    reviewed_at: Optional[str] = None

class AuditableClaim(BaseModel):
    claim_id: str
    claim_version: int = 1
    sub_question_id: str
    claim_type: Literal["fact", "metric", "inference"]
    claim_text: str
    business_impact: str                 # 对本品判断的影响说明
    evidence_spans: List[EvidenceSpan] = Field(default_factory=list)
    worksheet_id: Optional[str] = None   # metric 类结论必填
    limitations_and_counterexamples: List[str] = Field(default_factory=list)
    rewrite_count: int = 0               # 局部重写计数（上限 2）
    error_memory: List[ErrorTrace] = Field(default_factory=list) # 仅存局部重写时的成对错因记忆
    verification: VerificationStatus = Field(default_factory=VerificationStatus)

class ActionRecommendation(BaseModel):
    rec_id: str
    action_tag: Literal["Keep", "Improve", "Avoid", "Investigate"]
    recommendation_text: str
    supporting_claim_ids: List[str]      # 依赖的底层结论 ID
    expected_benefit: str
    tradeoffs: str
    validation_conditions: str
    publishable: bool = False            # 级联门禁：所依赖 Claim 必须全部合法批准

class AuditTrailExport(BaseModel):
    run_id: str
    plan_version: int
    report_version: int
    report_content_sha256: str           # 绑定报告版本指纹，防止旧版审阅覆盖新版
    export_mode: Literal["internal_review", "external_demo"]
    reviewer_name: Optional[str] = None
    reviewed_at: Optional[str] = None
    claim_decisions: List[Dict[str, Any]]
    audit_note: str = "普通离线审阅记录用于过程追溯；如需身份认证或防抵赖数字签名，须另接入服务端认证与签名体系。"
```

---

## 六、 工程目录结构与团队协作矩阵

### 6.1 仓库目录规划

```text
SpecAudit-Agent/
├── README.md                  # 架构说明、快速启动命令、消融评测汇总
├── pyproject.toml             # 依赖管理 (langgraph, pydantic, playwright, lancedb, rank-bm25, fastapi)
├── langgraph.json             # LangGraph Server 入口配置（直接支持 LangGraph Studio 与官方开源工作台接入）
├── .env.example               # 模型路由 Key、预算默认上限、环境后端类型(local/docker/sandbox)配置
├── configs/
│   ├── categories.yaml        # 智能手机标准字段、单位换算表与多变量归因禁止清单
│   └── budgets.yaml           # 补证(1)/重写(2)上限 + SWE-agent 熔断(连续错3/同错2/总调12)配置
├── core/
│   ├── schemas.py             # 全量 Pydantic 契约（含 ErrorTrace/AuditVerdict/Worksheet/Claim/AuditTrail）
│   ├── env.py                 # 独立执行环境层抽象 (EnvironmentBackend / LocalIsolatedEnv / ContainerSandbox)
│   ├── db.py                  # SQLite 状态/版本/底稿/错误日志持久化 + evidence_registry.json 导出
│   ├── collector.py           # 通过 EnvironmentBackend 调度的 Playwright 抓取、净化、SHA-256 与纯文本提取
│   ├── extractor.py           # Zero-Tool + 随机定界标签结构化抽取
│   ├── calculator.py          # 确定性指标计算、去重分母统计与 CalculationWorksheet 生成
│   ├── rag.py                 # 评论切片向量 + BM25 混合检索（支持按 run_id/SKU/平台/时间窗/反例过滤）
│   ├── runner_subagent.py     # 沙箱执行 Sub-agent（集中处理 CLI/Python 脚本与成对 Error Memory 自修复）
│   ├── auditor_subagent.py    # 独立审查 Sub-agent（隔离上下文承担 L2 软审查与只读复算审计）
│   ├── verifier.py            # 中间契约检查 + L1 硬校验前置拦截 + 调度 auditor_subagent + 发布级联门禁
│   └── graph.py               # LangGraph 主工作流（出口单通道汇流 Verifier）、幂等恢复与计划变更调度
├── workbench/
│   ├── exporter.py            # 权限过滤（阻断 internal_only）+ 单文件 srcdoc 打包器
│   ├── template.html          # 离线双栏审计工作台（证据定位高亮、底稿查看、批注与 audit_trail.json 导出）
│   └── protocol_adapter.py    # 在线工作台协议适配（对齐 LangGraph interrupt/resume 与开源工作台状态流）
├── eval/
│   ├── gold_dataset.json      # 3 类场景冻结评测集 + 边界压力用例
│   └── run_ablation.py        # 基于固定环境快照的自动化消融与人工介入前后指标统计脚本
├── tests/                     # 单元测试（环境隔离、SWE熔断与ErrorMemory、L1校验、多变量保护、防泄密）
└── demo_bundle/
    └── demo_audit_report.html # 仅含 public/自建数据的离线演示包（可部署 GitHub Pages）
```

> **安全隔离**：`data/runs/`（单次运行隔离工作区、原始抓取缓存、SQLite 库、本地索引、内部材料）与 `.env` 严格写入 `.gitignore`。

### 6.2 四方并行协作分工

| 角色 | 负责范围 | 协作交付契约 |
| :--- | :--- | :--- |
| **MI / PM（业务方）** | 提供 P0 真实任务与手工样板、制定各场景分析口径、参与 Level 3 人工复核与验收评估 | P0 样板基准、场景评测真值、上线阈值拍板 |
| **数据与环境研发** | `env.py`、`collector.py`、`extractor.py`、`calculator.py`、`rag.py`、`db.py`、`runner_subagent.py` | `EnvironmentBackend` 沙箱接口、执行 Sub-agent（含 Error Memory 熔断）、`EvidenceRecord`、`CalculationWorksheet` |
| **Agent 与校验研发** | `schemas.py`、`graph.py`、`verifier.py`、`auditor_subagent.py`、`langgraph.json` | LangGraph 出口汇流状态机、中间契约门禁、L1 硬校验 + L2 独立审查 Sub-agent |
| **工作台前端研发** | `workbench/exporter.py`、`workbench/template.html`、`protocol_adapter.py` | `srcdoc` 高亮定位、底稿抽屉展示、版本绑定导回、防泄密过滤与官方工作台接入 |

---

## 七、 分阶段实施路线与可量化验收（P0 → P3）

严格坚持**“P0 先让真人用真实任务验证闭环，再按反馈投入后续编排开发”**的渐进原则：

| 阶段 | 核心交付任务 | 可量化验收标准（DoD） |
| :--- | :--- | :--- |
| **P0：业务样板与证据底座**<br>（试点决策门） | 1. MI/PM 选定 1 个真实任务（如某功能上线评估），选取 3 款竞品、1 个核心卖点，手工完成一份标准样板。<br>2. 研发实现 `schemas.py`、`env.py`（`LocalIsolatedEnv` 按 `run_id` 隔离）、`db.py`、固定快照加载、`calculator.py` 及 Level 1 校验器，生成包含 **1 条参数事实 + 1 条可复算指标 + 1 条口碑判断**（混入 1 条反例/弱证据干扰项）的简易复核包。 | 邀请**另一位不参与制作的研究员**现场核验，必须同时满足：<br>1. 能顺着 `EvidenceSpan` 定位到网页原文；<br>2. 能按 `CalculationWorksheet` 独立复算出完全一致的指标；<br>3. 能一眼识别并退回那条证据不足的推断；<br>4. 多次运行之间沙箱工作区完全隔离不串数据。<br>**P0 验收通过后，方可批准 P1–P3 研发投入。** |
| **P1：单场景端到端闭环** | 实现 `graph.py`、`langgraph.json`、`runner_subagent.py`（含基础错误熔断与成对 Error Memory）与 `SqliteSaver`，打通“简报 → 选品规划 → `[interrupt() #1]` → 独立环境采集与计算 → 生成 → 出口汇流 L1 校验 → 简版人工审阅”全链路，跑通 P0 同款业务场景。 | 1. 负责人可在中断点（及 LangGraph Studio 本地调试界面）修改竞品与维度，进程重启后严格按已确认的 `plan_version` 幂等继续，不重复入库；<br>2. 报告成稿直接回答简报中的原始业务问题；任何分支均无法绕过 `Verifier` 直接导出。 |
| **P2a：RAG 补证与独立审查闭环**<br>（稳固单场景） | 在 P0/P1 同一业务场景下，上线 `rag.py`（混合检索 + 分母统计 + 反例检索）、`auditor_subagent.py`（上下文隔离 L2 审查）、SWE-agent 完整错误指纹早停、局部补证（1 轮）与重写循环（2 次）、计划变更记录及可选容器化环境后端（Docker/Sandbox）。 | 1. 面对意外线索，系统能准确区分“范围内补证”与“超范围提请变更”，并留下变更理由；<br>2. 故意注入错引、篡改数值、跨口径对比或“自放水算术脚本”，L1/独立审查 Sub-agent 能准确拦截并附成对错因退回局部修复；连续错 3 次或同错 2 次准确熔断；<br>3. 容器/沙箱环境下采集与解析完全脱离宿主机目录。 |
| **P2b：多场景泛化扩展** | 将稳定后的工作流扩展覆盖“新产品立项”与“产品复盘”另外两类业务场景，完善场景化简报解析与报告模板调度。 | **同一组 3–5 款手机用于不同业务场景时**，能产出有合理差异的选品理由、比较维度与输出重点，不再千篇一律。 |
| **P3：双模工作台与试点评估** | 完成 `workbench/` 完整离线双栏工作台（`srcdoc` 高亮、底稿溯源、级联发布门禁、版本防覆盖导回、`external_demo` 防泄密过滤）与 `protocol_adapter.py`（兼容 LangChain 官方开源工作台在线审阅模式）；构建冻结评测集 `gold_dataset.json` 与 `run_ablation.py`。 | 1. 断网双击单文件可定位全部引文与计算底稿并完成批注导出；<br>2. 在线模式可通过 LangGraph 标准协议接入开源工作台完成断点续跑与审阅；<br>3. 导回旧版 `audit_trail.json`（`report_content_sha256` 不匹配）时被系统拒绝；含未批准依赖的建议无法进入发布报告；<br>4. 在冻结独立环境中产出完整消融与人工效能对照报告。 |

---

## 八、 评测体系、消融实验与上线评估

### 8.1 独立评测案例集设计

评测集覆盖三类业务场景的独立案例，并强制包含以下 **8 类边界压力场景**（按“总注入次数 / 拦截次数 / 漏放次数”实事求是计数，不做“100% 免疫”等绝对化承诺）：

1. 新机关键参数缺失（`partial` / `N/A` 容错，不编造）
2. 错引与篡改数值（Level 1 精准拦截）
3. 多配置/价格口径混淆（如 `12+256G → 16+512G` 禁止单因子归因、跨渠道禁比）
4. 孤立痛点与冲突证据（未绑定卖点条件且无分母时不妄断“高频翻车”，主动呈现反例）
5. 评论区自然语言提示词注入（统计测试集总注入样本数中的拦截率与工具零误触发）
6. 计划外高价值新线索（验证范围内补证 vs 超范围提请变更判断）
7. 补证/时间预算耗尽（验证优雅停止与缺口明示）
8. 进程中断恢复与旧版审阅拦截（验证幂等续跑与版本防覆盖）

### 8.2 消融实验与人工效能对照表（`eval/run_ablation.py`）

在**固定相同可用数据源、相同时间与调用预算**的前提下，对照四组系统配置，并**拆分统计“人工介入前（自动流程）”与“人工复核后”两阶段数据**：

| 实验对照组 | 配置说明 | 核心量化观测指标（全量记录样本数与分母） |
| :--- | :--- | :--- |
| **G0: 基础对照** | 普通 LLM + 搜索/网页读取（无底稿、无门禁） | 1. 数据与数值正确率<br>2. 引文有效率<br>3. **人工介入前：无依据/越界判断放行数（假阴性）**<br>4. **人工介入前：正确结论被误拦数/误拦率（假阳性）**<br>5. 关键业务问题覆盖率<br>6. **每份报告 / 每条结论人工复核耗时**<br>7. 单次运行总耗时与 Token/API 成本 |
| **G1: 固定模板** | 确定性底稿 + 固定维度模板 + L1/L2 门禁（无自主规划/补证） | 同上（评估工程门禁本身对幻觉与算错的压制效果） |
| **G2: 自主规划** | G1 + LLM 自主选品与框架规划（允许发现计划外线索） | 同上（另由业务方评估：**新增维度是否真改变了决策**，还是制造无效噪音） |
| **G3: 完整版（含受控补证）** | G2 + 局部 RAG 补证 + 反例检索 + 完整三层复核 | 同上（同时统计经 Level 3 人工复核后的最终交付准确率与真实人工提效幅度） |

> **上线拍板机制**：试点结束后，MI/PM 业务团队根据 G0→G3 的**漏放率、误拦率、新增维度有效率、单份报告人工复核总耗时**四项实测结果共同确定准入阈值，达标后方可转入常态化生产使用。
