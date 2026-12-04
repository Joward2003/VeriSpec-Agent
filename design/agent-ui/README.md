# SpecAudit 桌面工作台 UI 概念稿

为产品经理、竞品分析师和审阅人设计。界面沿用当前项目的三种业务场景和审阅门禁，以浅色桌面工作台组织任务。进度与证据并排，审阅时可从一条结论直接定位高亮原文并打开计算底稿。截图中的运行时间为示例。

## 保存的参考图

| 参考 | 借鉴点 | 本地图片 |
| --- | --- | --- |
| [ChatGPT Deep Research](https://openai.com/index/introducing-deep-research/) · [使用指南](https://help.openai.com/en/articles/10500283-search-in-chatgpt) | scoped request、先审计划再执行、可追溯引用。所保存的官方图片是发布配图。 | [OpenAI 官方配图](references/01-openai-deep-research.png) |
| [Manus Cloud Browser](https://manus.im/docs/features/cloud-browser) | 活动和当前可观察产物并排，执行步骤可见。 | [Manus 界面](references/02-manus-agent-activity.png) |
| [LangChain Agent Inbox](https://github.com/langchain-ai/agent-inbox) | 将待人工处理的事项与普通运行记录分开，给审阅动作明确入口。 | [Agent Inbox 界面](references/03-langchain-agent-inbox.png) |
| 本地 SpecAudit 工作台 | 当前调研入口、术语及阶段。 | [当前界面截屏](references/00-specaudit-current.png) |

## 审阅页定稿 · 三栏与固定步骤条

| 区域 | 固定规则 |
| --- | --- |
| 顶部步骤条 | 需求 → 计划 → 执行 → 审阅。已完成为绿色圆形对号，当前为蓝色数字圆，待进行为灰色数字圆。阶段进入或完成时更新状态。步骤条在全局顶栏锚定，选证据、展开底稿和收展左侧栏都沿用同一位置与顺序 |
| 左栏 | 导航可收为图标栏，并保留用于恢复展开的按钮。展开或收起时保留当前审阅状态 |
| 中栏 | 待审结论、来源入口、核算底稿、审阅操作及批注 |
| 右栏 | 网页快照原文独立占一栏，保留来源地址、原文高亮和独立滚动。收起导航后让原文获得更多阅读空间，维持当前信源和高亮位置 |

[左栏展开稿](concepts/04-evidence-review-v3-expanded.png) · [左栏收起稿](concepts/04-evidence-review-v3-collapsed.png)

两张图为内置 ImageGen 编辑稿。后续实现以表中布局和状态规则为准。

## 底栏导出

底栏只有两个入口，按同一份调研记录导出。

| 操作 | 设计规格 |
| --- | --- |
| 导出底稿 | 适合二次整理与复算。包含结构化参数对比、数值与单位、版本和价格口径、计算公式及输入。每条记录保留对应信源编号、网址与原文定位，取证时间随记录提供 |
| 导出报告 | 点击后选 DOCX 或 PDF。两种版本内容一致，先给出结论摘要，再呈现关键图表、参数对照、比较口径与可点击的来源。DOCX 供编辑，PDF 供阅读与分享 |

[DOCX 报告样张](examples/SpecAudit-competitive-research-v2.docx) · [PDF 报告样张](examples/SpecAudit-competitive-research-v2.pdf)

报告样张改编自 [Market Intelligence Tools 的 Market Research Report Template](https://marketintelligencetools.com/templates/market-research-report/)，保留报告信息表、摘要优先的顺序和编号章节。[下载的原始 Word 模板](references/market-research-report-original.docx)

新版样张共三页。第一页给出结论与调研口径，第二页以价格图、电池容量图和参数矩阵支持判断，第三页列出建议、复算公式、原文快照和可点击信源。

<details>
<summary>底栏修订的 ImageGen 提示词</summary>

```text
Use case: precise-object-edit. Use the one supplied SpecAudit screenshot as the edit target. Replace ONLY the bottom toolbar filling the last roughly 82px of the canvas. Preserve its original white backdrop, thin top divider, and the same bottom-right action alignment. Remove every existing label, radio, divider and button inside the bottom bar entirely. Now put EXACTLY TWO buttons at the bottom right with quiet blank space to their left: a secondary white button with fine blue-gray outline, a small download icon and the exact Chinese text "导出底稿"; then a solid cobalt blue primary button with the exact Chinese text "导出报告" and a small down chevron to the right to indicate the format menu. No visible menu, additional labels, badge, extra buttons, captions, destination radios, or old text in the footer. Approximate each button 150px wide with a 12px gap. Use restrained visual style matching the provided original. Do not move, rerender or edit ANYTHING above that toolbar: preserve the fixed checked workflow header, navigation state, three-column layout, evidence src_004, audit panel and its buttons, all text and every current selection, all relative positions and image aspect. Return only the revised whole screenshot.
```

</details>

<details>
<summary>展开态的 ImageGen 提示词</summary>

```text
Use case: precise-object-edit, UI mockup. Image 1 is the base SpecAudit audit screen to edit. Image 2 is the exact visual pattern for the top workflow stepper. Produce ONE full-bleed high fidelity desktop 16:10 screenshot showing the navigation EXPANDED, no outer browser chrome. Keep the existing SpecAudit brand, blue-white calm UI, data, typography, and overall visual identity, with limited layout changes specified here.
Header: fixed white global bar. Title "证据审阅" on left. Centered horizontal workflow with thin neutral connectors and equal spacing, matching Image 2 exactly in style: green filled circle with white check mark followed by "需求"; green checked circle "计划"; green checked circle "执行"; blue filled circle containing white numeral 4 followed by blue "审阅". No underline. The current stage alone is blue. Right edge small amber status "待审阅". Stable header independent of sidebar. Use exactly four workflow nodes.
Body: exactly three columns separated by two clear vertical gutters. Column one expanded cool slate navigation rail about 200px, logo and wordmark "SpecAudit", clear unlabeled icon button near the top edge for collapse looking like a panel with left-pointing chevron. Same original menu "新建调研", "运行记录", "审阅队列" with the latter selected. Column two about 585px, heading "待审结论", selected case text "同口径首发价差为 −300 元", working status chips "L1 已核实", "L2 已核实", "L3 待审阅", citation chips "src_001" and selected "src_004". Secondary finding "3 款样本均支持 120Hz LTPO". Under these findings, in the SAME middle column, a compact "核算底稿", with exact formula "4199 − 4499 = −300 元" and the two price inputs "Xiaomi 15  4499 元", "OPPO Find X8  4199 元". Then review buttons "批准", "退回修改", "驳回" and one short input labeled "审阅批注". Retain a modest bottom-page export toolbar.
Column three is a standalone wide white pane taking remaining width (about 48 percent of viewport), labelled "网页快照原文". This pane exclusively shows a saved webpage displayed on a dedicated browser-like canvas. Header row "src_004 · www.oppo.com", then actual original snapshot paragraphs with enough breathing space, title "OPPO Find X8 官方技术规格", exact visible original sentence "12GB+256GB 官方首发价 4199 元，6.59 英寸 120Hz LTPO 直屏，5630mAh 冰川电池，80W快充。" Use subtle yellow inline highlight only behind "官方首发价 4199 元". Right pane stays legible, full height, with simple horizontal separators and its own slim scrollbar. No worksheet, review buttons, or tabs in this column. Use precise, readable Chinese glyphs. Preserve 4199 and 4499, src_004 and src_001. Do not add filler content, more pages, diagrams, arrows, design labels, or unrequested features.
```

</details>

<details>
<summary>收起态的 ImageGen 提示词</summary>

```text
Use case: precise-object-edit. Image 1 is the approved expanded SpecAudit workbench. Render exactly the same desktop page with the left sidebar COLLAPSED. Single full-width 16:10 screenshot, same pixel canvas and color. Make only the following layout change: the broad sidebar turns into a 64px (4 percent canvas) icon rail. The logo mark and a clear right-pointing expand chevron at the top, and beneath three vertically stacked original navigation icons for new task, runs and review. No wordmark and no text labels in this narrow rail. Third review icon is blue selected. There must be no empty broad gutter between this compact rail and the main content. Start the existing middle column immediately after the rail and use the released horizontal room for the standalone right-hand webpage source column, which should get visibly wider. Preserve the exact same top workflow position at the same global screen coordinates: green tick circles against "需求", "计划", "执行", blue numbered 4 circle against "审阅", amber "待审阅". Preserve the thin connectors and alignment. Keep the middle contents and order: 待审结论, same selected finding and citation, 核算底稿 and exact formula "4199 − 4499 = −300 元", 批准 / 退回修改 / 驳回 and 审阅批注. Right "网页快照原文" with same "src_004 · www.oppo.com", exact existing source material and only highlight "官方首发价 4199 元". Preserve selected case, scroll target and footer. Right pane contains exclusively webpage snapshot. Output just the collapsed page, no labels explaining the comparison, no callouts, no additional redesign.
```

</details>

<details>
<summary>收起态标题栏对齐的 ImageGen 提示词</summary>

```text
Use case: precise-object-edit. The first image is the collapsed-navigation screenshot to edit. The second image is the approved expanded-navigation screenshot and is the pixel-position reference for the stepper ONLY. Transfer just the horizontal four-step indicator from the expanded screenshot onto the collapsed screenshot in EXACTLY the same absolute canvas position as image two. Shift the group right 67 pixels from image one, without changing gaps, vertical position, icons, text, line lengths or scale. At the 1586px-wide output the four circular icon centers in the resulting image should be approximately x=586, 786, 989, 1193, y=34. Use green circles with check marks before 需求, 计划, 执行 and a blue circle with 4 before 审阅. Preserve the first screenshot's collapsed icon navigation, title, panels, values, evidence, selected rows and footer as-is. Do not expand the sidebar from image one; image two is only used for the global stepper position. No additional text, no other edits.
```

</details>

## 交付图

| 图稿 | 可见交互 |
| --- | --- |
| [新建调研](concepts/01-new-research.png) | 编辑目标、选择业务场景与候选机型、生成研究计划 |
| [确认研究计划](concepts/02-plan-approval.png) | 核对选品理由、比较维度与口径。批准开始采集，也可以退回调整 |
| [调研执行](concepts/03-execution.png) | 查看已完成与执行中的节点。切换活动对应的来源和快照摘录 |
| 证据审阅 · [展开](concepts/04-evidence-review-v3-expanded.png) / [收起](concepts/04-evidence-review-v3-collapsed.png) | 独立原文栏，逐条审阅并填写批注。底栏只保留导出底稿和导出报告 |
| [交互流程](concepts/05-interaction-flow.png) | 主线、澄清、计划退回、证据不足、审阅门禁、离线导出与版本回导 |

## 状态约定

- 用蓝色突出当前阶段与主操作。成功、待处理和失败均应有可读标签；键盘焦点可见。
- 证据预览可随选中条目更新。切换条目时，审阅批注和决定按结论保留。
- 计划获批前保持采集未开始。执行异常或预算耗尽时说明现有证据及缺口。主线图里的界面和按钮属于概念设计。
- 发布时只纳入通过校验且获批的结论。依赖未通过的建议受阻。离线审阅可以先导出文件，回导校验报告版本及 SHA-256。

## 生成方式与提示词

01–04 使用内置 ImageGen，结合保存参考图的观察结果编写提示词。05 按流程和状态规格绘制为确定性的 PNG。正常工作台中的规格与价格以采集证据和核算底稿为准。

<details>
<summary>01-new-research 的 ImageGen 提示词</summary>

```text
Use case: ui-mockup. Output one single full-bleed landscape desktop app interface design, 16:10 aspect if possible, flat orthographic screenshot, no physical monitor/browser frame. This is an original design for SpecAudit, a Chinese B2B smartphone competitive-research and audit workbench for product managers and market researchers. Premium editorial precision and sober tool UI. Fixed 208px cool light slate left rail, 56px white header with precise 1px hairline, spacious main content, ink navy #14243A, crisp cobalt #2459C8 for selected items and primary actions, #F4F6F8 near-white background, pure white work surfaces, emerald for audited success, amber for attention and evidence highlights. Small 4–8px radii. Deliberate alignment on a shared 12-column grid. Modern Chinese sans serif (Noto Sans SC) with regular and semibold weights, clear letterforms, sufficient contrast. Crisp screens, functional information only, clear primary action. Left rail uses slim familiar line icons, little solid-blue folded-page logo and exact wordmark "SpecAudit", menu labels "新建调研", "运行记录", "审阅队列". Active item has a quiet powder-blue fill. Core stages in a thin top horizontal text rail when requested: "需求", "计划", "执行", "审阅". This is an independent visual identity: borrow abstract interaction patterns from Agent Inbox's action-required grouping, Manus's timeline-next-to-output, and research agents' scoped request entry, without reproducing any existing product's page, icons, colors, or identifying text. No gradients, huge ornamental text, extra badges, gratuitous metrics, made-up percentages, artificial charts, heavy shadows, typography effects, illustration, logo other than SpecAudit, or filler text. Render supplied Chinese labels accurately and keep unspecified copy minimal. Professional bilingual model names where supplied.
Screen: new research. Active nav "新建调研". Main content is a tidy centered two-column workspace. Left main content 68% starts "新建竞品调研". One large textarea with label "调研目标" and text "比较 Xiaomi 15、OPPO Find X8 与 vivo X200 的官方首发价及 120Hz LTPO 支持情况。". Beneath is a horizontal clearly labeled single-select row "业务场景" with options "功能上线", "新品立项", "上市复盘" and 功能上线 selected. A compact row "候选机型" has three slim removable chips with "Xiaomi 15", "OPPO Find X8", "vivo X200". Strong button "生成研究计划" aligned to the lower right of this form. Right supporting panel titled "信源范围", neat small list "品牌官网", "授权渠道", "公开评测". Low-contrast quiet footer helper "批准计划后开始采集". Compose form inputs with enough visual breathing room. Only the primary action and current selection use cobalt.
```

</details>

<details>
<summary>02-plan-approval 的 ImageGen 提示词</summary>

```text
Use case: ui-mockup. Output one single full-bleed landscape desktop app interface design, 16:10 aspect if possible, flat orthographic screenshot, no physical monitor/browser frame. This is an original design for SpecAudit, a Chinese B2B smartphone competitive-research and audit workbench for product managers and market researchers. Premium editorial precision and sober tool UI. Fixed 208px cool light slate left rail, 56px white header with precise 1px hairline, spacious main content, ink navy #14243A, crisp cobalt #2459C8 for selected items and primary actions, #F4F6F8 near-white background, pure white work surfaces, emerald for audited success, amber for attention and evidence highlights. Small 4–8px radii. Deliberate alignment on a shared 12-column grid. Modern Chinese sans serif (Noto Sans SC) with regular and semibold weights, clear letterforms, sufficient contrast. Crisp screens, functional information only, clear primary action. Left rail uses slim familiar line icons, little solid-blue folded-page logo and exact wordmark "SpecAudit", menu labels "新建调研", "运行记录", "审阅队列". Active item has a quiet powder-blue fill. Core stages in a thin top horizontal text rail when requested: "需求", "计划", "执行", "审阅". This is an independent visual identity: borrow abstract interaction patterns from Agent Inbox's action-required grouping, Manus's timeline-next-to-output, and research agents' scoped request entry, without reproducing any existing product's page, icons, colors, or identifying text. No gradients, huge ornamental text, extra badges, gratuitous metrics, made-up percentages, artificial charts, heavy shadows, typography effects, illustration, logo other than SpecAudit, or filler text. Render supplied Chinese labels accurately and keep unspecified copy minimal. Professional bilingual model names where supplied.
Screen: plan confirmation. Same application chrome and widths, active nav "运行记录". Title "确认研究计划". Show stage strip with 需求 completed, 计划 in cobalt, 执行 and 审阅 dormant; an amber unobtrusive state badge "待确认". Main region left 68% is a clean editorial plan sheet. Heading "选品与理由"; compact table headers exactly "机型", "比较角色", "选品理由". Rows for Xiaomi 15, OPPO Find X8 and vivo X200 labeled with very short realistic Chinese role and rationale. Under the table left-aligned "比较维度" with 3 checked rows "同口径首发价", "120Hz LTPO", "重负载体验". Right panel title "口径约束" with three clean input-like values "中国市场", "官方渠道", "首发价". Right panel includes "授权信源" small list "品牌官网", "公开评测". Bottom aligned quiet button "退回调整" and filled primary "批准并开始采集". Avoid modal overlay because users need to compare plan and scope.
```

</details>

<details>
<summary>03-execution 的 ImageGen 提示词</summary>

```text
Use case: ui-mockup. Output one single full-bleed landscape desktop app interface design, 16:10 aspect if possible, flat orthographic screenshot, no physical monitor/browser frame. This is an original design for SpecAudit, a Chinese B2B smartphone competitive-research and audit workbench for product managers and market researchers. Premium editorial precision and sober tool UI. Fixed 208px cool light slate left rail, 56px white header with precise 1px hairline, spacious main content, ink navy #14243A, crisp cobalt #2459C8 for selected items and primary actions, #F4F6F8 near-white background, pure white work surfaces, emerald for audited success, amber for attention and evidence highlights. Small 4–8px radii. Deliberate alignment on a shared 12-column grid. Modern Chinese sans serif (Noto Sans SC) with regular and semibold weights, clear letterforms, sufficient contrast. Crisp screens, functional information only, clear primary action. Left rail uses slim familiar line icons, little solid-blue folded-page logo and exact wordmark "SpecAudit", menu labels "新建调研", "运行记录", "审阅队列". Active item has a quiet powder-blue fill. Core stages in a thin top horizontal text rail when requested: "需求", "计划", "执行", "审阅". This is an independent visual identity: borrow abstract interaction patterns from Agent Inbox's action-required grouping, Manus's timeline-next-to-output, and research agents' scoped request entry, without reproducing any existing product's page, icons, colors, or identifying text. No gradients, huge ornamental text, extra badges, gratuitous metrics, made-up percentages, artificial charts, heavy shadows, typography effects, illustration, logo other than SpecAudit, or filler text. Render supplied Chinese labels accurately and keep unspecified copy minimal. Professional bilingual model names where supplied.
Screen: running activity with neighboring evidence preview. Active nav "运行记录". Title "调研执行中"; subtitle short "Xiaomi 15 · OPPO Find X8 · vivo X200". Stage strip shows 需求 and 计划 checked, 执行 cobalt, 审阅 muted. Below split 56/44: left "执行轨迹" with a clean sparse vertical timestamp-style activity list and visible semantic icons for "计划已批准", "搜索权威信源", "采集网页快照", "提取规格参数", "核算与校验". First three done, fourth current in dark blue, last pending. The active event reveals a nested simple horizontal source row showing "src_005" and "OPPO 官方规格". Right white evidence preview labeled "当前证据" with thin browser-like in-app domain row "www.oppo.com", page heading "OPPO Find X8 官方技术规格", and blue selected evidence label "src_005". A simple highlighted text line "12GB+256GB 官方首发价 4199 元". State summary line beneath the timeline "校验完成后进入审阅". Design shows observable work and remaining step. No fake percentage, graphs, abstract illustrations, stop buttons, or explicit controls that aren't supplied.
```

</details>

<details>
<summary>04-evidence-review 的 ImageGen 提示词</summary>

```text
Use case: ui-mockup. Output one single full-bleed landscape desktop app interface design, 16:10 aspect if possible, flat orthographic screenshot, no physical monitor/browser frame. This is an original design for SpecAudit, a Chinese B2B smartphone competitive-research and audit workbench for product managers and market researchers. Premium editorial precision and sober tool UI. Fixed 208px cool light slate left rail, 56px white header with precise 1px hairline, spacious main content, ink navy #14243A, crisp cobalt #2459C8 for selected items and primary actions, #F4F6F8 near-white background, pure white work surfaces, emerald for audited success, amber for attention and evidence highlights. Small 4–8px radii. Deliberate alignment on a shared 12-column grid. Modern Chinese sans serif (Noto Sans SC) with regular and semibold weights, clear letterforms, sufficient contrast. Crisp screens, functional information only, clear primary action. Left rail uses slim familiar line icons, little solid-blue folded-page logo and exact wordmark "SpecAudit", menu labels "新建调研", "运行记录", "审阅队列". Active item has a quiet powder-blue fill. Core stages in a thin top horizontal text rail when requested: "需求", "计划", "执行", "审阅". This is an independent visual identity: borrow abstract interaction patterns from Agent Inbox's action-required grouping, Manus's timeline-next-to-output, and research agents' scoped request entry, without reproducing any existing product's page, icons, colors, or identifying text. No gradients, huge ornamental text, extra badges, gratuitous metrics, made-up percentages, artificial charts, heavy shadows, typography effects, illustration, logo other than SpecAudit, or filler text. Render supplied Chinese labels accurately and keep unspecified copy minimal. Professional bilingual model names where supplied.
Screen: evidence audit and release prep. Active nav "审阅队列". Top title "证据审阅", stage strip 审阅 selected. Layout 54% findings/editor and 46% record viewer. Left column under "待审结论" has selected price conclusion "同口径首发价差为 −300 元", L1 and L2 green chips, L3 amber "待审阅", source link chips "src_001" "src_005", control "查看底稿". One understated adjacent finding below "3 款样本均支持 120Hz LTPO". On selected finding show review action row exactly "批准", "退回修改", "驳回" and labeled visible comment field "审阅批注". Right column is larger dominant evidence display section with tabs "原文快照", "核算底稿" and selected "原文快照". Narrow source bar "src_005 · www.oppo.com". Body heading "OPPO Find X8 官方技术规格", amber inline highlight around "首发价 4199 元". A slim unobtrusive drawer summary below "核算底稿", "4199 − 4499 = −300 元" with tabular numerals. Main bottom right has "内部审阅 / 对外演示" destination and "导出审阅记录" active button; beside it "发布报告" disabled pending approval. Release affordance uses a visibly disabled appearance, readable. Focus is the connection of finding to highlighted source, ample room for legible Chinese, no unnecessary graphs.
```

</details>

<details>
<summary>03-execution 的定向修订提示词</summary>

```text
Use case: precise-object-edit. Make a focused text correction to this supplied SpecAudit desktop mockup. Preserve the entire original layout, grayscale, blue marks, size, timeline, and all other UI. Replace both instances of "src_005" with "src_004". In right column "主要规格" table, set the screen row value exactly "6.59 英寸 · 120Hz LTPO"; ensure processor value reads "天玑 9400". Change the highlighted row label on the left of that row from "内存与存储" to "首发价", leave highlighted right text "12GB+256GB 官方首发价 4199 元". All other content stays as pictured. Clear clean Chinese glyphs, landscape same aspect.
```

</details>

<details>
<summary>04-evidence-review 的定向修订提示词</summary>

```text
Use case: precise-object-edit. Correct the supplied SpecAudit review mockup with the smallest possible edit. Preserve all layout, components, positions, original style/color, and aspect. Replace each of the two visible "src_005" with "src_004", keeping "src_001" as is. Correct the display row on the right to "6.59 英寸，120Hz LTPO" and ensure the processor is exactly "天玑 9400". Name the worksheet's 4499 baseline row "Xiaomi 15" instead of "对比机型（基准）". Keep selected 4199 and formula exactly "4199 − 4499 = −300 元". Preserve all other text and relative placement. Use sharp legible glyphs.
```

</details>

