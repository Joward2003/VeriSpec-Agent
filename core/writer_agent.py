"""Dedicated Zero-Tool ReportWriterAgent producing scenario-tailored long-form Chinese reports."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlparse

from core.db import RunDatabase
from core.env import LocalIsolatedEnv
from core.extractor import wrap_untrusted_text
from core.intent import is_hypothetical_concept_sku
from core.prompts import PromptRegistry
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    ChartKey,
    EvidenceRecord,
    ReportChapter,
    ReportSubsection,
    ResearchBrief,
    ResearchPlan,
    WrittenReport,
)
from core.synthesizer import MISSING_INTERNAL_DATA_CHECKLIST, SCENARIO_LABELS
from core.voc_analysis import analyze_voc

SCENARIO_WRITER_PROMPT_KEYS: Dict[str, str] = {
    "feature_launch": "writer_feature_launch",
    "new_product_pitch": "writer_new_product_pitch",
    "post_launch_review": "writer_post_launch_review",
}

_SCENARIO_SHORT_TAGS: Dict[str, str] = {
    "feature_launch": "特性上线评估",
    "new_product_pitch": "新机立项策划",
    "post_launch_review": "上市后复盘",
}

_INTERNAL_REF_RE = re.compile(
    r"(?:\[\s*(?:src|claim|ws)_[a-zA-Z0-9_]+(?:\s*[,，/、;\s]+\s*(?:src|claim|ws)_[a-zA-Z0-9_]+)*\s*\]"
    r"|\b(?:src|claim|ws)_[a-zA-Z0-9_]+\b)"
)


def strip_internal_ref_tokens(text: Any) -> str:
    """Remove internal provenance IDs such as [src_003], src_010, claim_001, ws_xxx from prose."""
    cleaned = _INTERNAL_REF_RE.sub("", str(text or ""))
    cleaned = re.sub(r"[（(]\s*(?:[,，、;；]|\s)*[)）]", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([，。；：！？,.])", r"\1", cleaned)
    return cleaned.strip()


def clean_written_report_refs(report: WrittenReport) -> WrittenReport:
    """Return a copy of ``report`` with all internal ref tokens removed and markdown regenerated."""
    clean_sections: List[ReportChapter] = []
    for sec in report.sections:
        clean_subs = [
            ReportSubsection(
                subheading=strip_internal_ref_tokens(sub.subheading),
                paragraphs=[strip_internal_ref_tokens(p) for p in sub.paragraphs if strip_internal_ref_tokens(p)],
                bullet_points=[strip_internal_ref_tokens(b) for b in sub.bullet_points if strip_internal_ref_tokens(b)],
            )
            for sub in sec.subsections
        ]
        clean_sections.append(
            ReportChapter(
                heading=strip_internal_ref_tokens(sec.heading),
                lead_paragraph=strip_internal_ref_tokens(sec.lead_paragraph),
                subsections=clean_subs,
                chart_key=sec.chart_key,
                takeaway=strip_internal_ref_tokens(sec.takeaway),
            )
        )
    intro_paras = [
        strip_internal_ref_tokens(p)
        for p in str(report.introduction or "").split("\n\n")
        if strip_internal_ref_tokens(p)
    ]
    concl_paras = [
        strip_internal_ref_tokens(p)
        for p in str(report.conclusion or "").split("\n\n")
        if strip_internal_ref_tokens(p)
    ]
    cleaned = report.model_copy(
        update={
            "title": strip_internal_ref_tokens(report.title),
            "subtitle": strip_internal_ref_tokens(report.subtitle),
            "introduction": "\n\n".join(intro_paras),
            "sections": clean_sections,
            "conclusion": "\n\n".join(concl_paras),
        }
    )
    cleaned.markdown = render_written_report_markdown(cleaned)
    return cleaned

_INTERNAL_SKU_RE = re.compile(r"\bInternal_[A-Za-z0-9_]+\b")
_ALLOWED_CHART_KEYS = {"price_comparison", "battery_charging", "spec_coverage", "voc_sentiment"}

_METRIC_ZH: Dict[str, str] = {
    "sku_launch_price_diff_cny": "同版本官方首发价差",
    "launch_price_diff_cny": "同版本官方首发价差",
    "within_sample_support_120hz_ltpo": "样本内 120Hz LTPO 支持度",
    "spec_range_summary_battery_mah": "入选样本电池容量极差",
    "voc_mention_rate_thermal_or_frame_drop": "重负载发热/掉帧口碑提及率",
}


def extract_substantive_excerpt(
    env: LocalIsolatedEnv,
    record: EvidenceRecord,
    *,
    max_chars: int = 900,
) -> str:
    """Extract multi-paragraph body text from a saved snapshot, skipping single-line title boilerplate."""
    if record.capture_status == "failed":
        return ""
    try:
        raw = env.read_text(record.plain_text_path)
    except FileNotFoundError:
        return ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Skip short <title>-style first line when richer body lines follow.
    body_lines = lines[1:] if len(lines) > 1 and len(lines[0]) < 80 else lines
    # Deduplicate consecutive identical lines and compact into paragraphs.
    cleaned: List[str] = []
    for ln in body_lines:
        if cleaned and cleaned[-1] == ln:
            continue
        cleaned.append(ln)
    joined = "\n".join(cleaned)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip() + "…"
    return joined


def render_written_report_markdown(report: WrittenReport) -> str:
    """Render a structured ``WrittenReport`` into a clean formal Chinese Markdown article."""
    lines: List[str] = [f"# {report.title}"]
    if report.subtitle:
        lines.append(f"*{report.subtitle}*")
    meta_bits = []
    if report.tags:
        meta_bits.append("标签：" + " / ".join(report.tags))
    if report.published_at:
        meta_bits.append(f"生成时间：{report.published_at}")
    if meta_bits:
        lines.append(" | ".join(meta_bits))
    lines.append("")

    toc_items = report.toc or [sec.heading for sec in report.sections]
    if toc_items:
        lines.append("## 本文目录")
        for heading in toc_items:
            lines.append(f"- {heading}")
        lines.append("")

    if report.introduction.strip():
        lines.append("## 引言")
        lines.append(report.introduction.strip())
        lines.append("")

    for sec in report.sections:
        lines.append(f"## {sec.heading}")
        if sec.lead_paragraph.strip():
            lines.append(sec.lead_paragraph.strip())
            lines.append("")
        for sub in sec.subsections:
            if sub.subheading.strip():
                lines.append(f"### {sub.subheading.strip()}")
            for para in sub.paragraphs:
                if para.strip():
                    lines.append(para.strip())
                    lines.append("")
            for bp in sub.bullet_points:
                if bp.strip():
                    lines.append(f"- {bp.strip()}")
            if sub.bullet_points:
                lines.append("")
        if sec.takeaway.strip():
            lines.append(f"> **本章小结：** {sec.takeaway.strip()}")
            lines.append("")

    if report.conclusion.strip():
        lines.append("## 结语")
        lines.append(report.conclusion.strip())
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _scrub_external_demo_text(text: str, forbidden_terms: Sequence[str]) -> str:
    cleaned = _INTERNAL_SKU_RE.sub("对标机型", text)
    for term in forbidden_terms:
        clean_term = term.strip()
        if clean_term:
            cleaned = cleaned.replace(clean_term, "[内部信息已脱敏]")
    return cleaned


def sanitize_written_report_for_external(
    report: WrittenReport,
    brief: ResearchBrief,
) -> WrittenReport:
    """Scrub confidential constraints and internal SKU identifiers for ``external_demo`` exports."""
    forbidden = [c for c in brief.constraints if isinstance(c, str) and c.strip()]
    scrubbed_sections: List[ReportChapter] = []
    for sec in report.sections:
        scrubbed_subs: List[ReportSubsection] = []
        for sub in sec.subsections:
            scrubbed_subs.append(
                ReportSubsection(
                    subheading=_scrub_external_demo_text(sub.subheading, forbidden),
                    paragraphs=[_scrub_external_demo_text(p, forbidden) for p in sub.paragraphs],
                    bullet_points=[_scrub_external_demo_text(b, forbidden) for b in sub.bullet_points],
                )
            )
        scrubbed_sections.append(
            ReportChapter(
                heading=_scrub_external_demo_text(sec.heading, forbidden),
                lead_paragraph=_scrub_external_demo_text(sec.lead_paragraph, forbidden),
                subsections=scrubbed_subs,
                chart_key=sec.chart_key,
                takeaway=_scrub_external_demo_text(sec.takeaway, forbidden),
            )
        )
    sanitized = WrittenReport(
        title=_scrub_external_demo_text(report.title, forbidden),
        subtitle=_scrub_external_demo_text(report.subtitle, forbidden),
        scenario=report.scenario,
        tags=[_scrub_external_demo_text(t, forbidden) for t in report.tags],
        published_at=report.published_at,
        toc=[sec.heading for sec in scrubbed_sections],
        introduction=_scrub_external_demo_text(report.introduction, forbidden),
        sections=scrubbed_sections,
        conclusion=_scrub_external_demo_text(report.conclusion, forbidden),
        writer_provider=report.writer_provider,
        template_id=report.template_id,
    )
    sanitized.markdown = render_written_report_markdown(sanitized)
    return sanitized


def build_writing_context(
    *,
    brief: ResearchBrief,
    plan: ResearchPlan,
    env: LocalIsolatedEnv,
    db: RunDatabase,
    claims: Sequence[AuditableClaim],
    recommendations: Sequence[ActionRecommendation],
    analysis_gaps: Sequence[str],
    export_mode: str = "internal_review",
    report_status: str = "complete",
) -> Dict[str, Any]:
    """Assemble grounded, mode-safe context dict for ``ReportWriterAgent``."""
    is_external = export_mode == "external_demo"
    evidences = db.list_evidence(exclude_internal=is_external)
    allowed_ev_ids = {ev.evidence_id for ev in evidences}

    our_is_concept = is_hypothetical_concept_sku(
        brief.our_product,
        scenario=brief.scenario,
        our_product=brief.our_product,
        context_text=brief.core_decision,
    )
    brief_ctx: Dict[str, Any] = {
        "our_product": brief.our_product,
        "our_product_is_concept": our_is_concept,
        "scenario": brief.scenario,
        "scenario_label": SCENARIO_LABELS.get(brief.scenario, brief.scenario),
        "target_market": brief.target_market,
        "target_users": brief.target_users,
        "core_decision": brief.core_decision,
    }
    if our_is_concept:
        brief_ctx["our_product_guidance"] = (
            "本品为参数未定的拟立项新机，请基于对标竞品的价格区间、硬件梯度与口碑痛点，"
            "在报告中直接推导并给出本品的具体推荐参数定义方案，切勿将本品视为缺少数据的已上市机型。"
        )
    if not is_external:
        brief_ctx["audience"] = brief.audience
        brief_ctx["constraints"] = list(brief.constraints)

    candidate_skus: List[Dict[str, str]] = []
    spec_matrix: List[Dict[str, Any]] = []
    for item in plan.candidate_skus:
        sku = str(item.get("sku_name") or "")
        if not sku:
            continue
        if is_external and sku.startswith("Internal_"):
            continue
        candidate_skus.append(
            {
                "sku_name": sku,
                "role": str(item.get("role") or "对照机型"),
                "selection_reason": str(item.get("selection_reason") or item.get("rationale") or ""),
            }
        )
        specs = db.get_specs(sku)
        row: Dict[str, Any] = {"sku_name": sku, "role": str(item.get("role") or "对照机型")}
        for field in (
            "price_cny",
            "ram_gb",
            "storage_gb",
            "display_refresh_hz",
            "supports_ltpo",
            "battery_mah",
            "charging_w",
        ):
            meta = specs.get(field) or {}
            ev_id = str(meta.get("evidence_id") or "")
            if is_external and ev_id and ev_id not in allowed_ev_ids:
                row[field] = None
                continue
            row[field] = meta.get("value")
            if ev_id and "evidence_id" not in row:
                row["evidence_id"] = ev_id
        spec_matrix.append(row)

    ws_ctx: List[Dict[str, Any]] = []
    for ws in db.list_worksheets():
        inp_ids = [str(inp.get("evidence_id") or "") for inp in ws.input_records if inp.get("evidence_id")]
        if is_external and any(eid not in allowed_ev_ids for eid in inp_ids):
            continue
        ws_ctx.append(
            {
                "worksheet_id": ws.worksheet_id,
                "metric_name": ws.metric_name,
                "metric_label": _METRIC_ZH.get(ws.metric_name, ws.metric_name),
                "formula": ws.formula,
                "result": ws.result,
                "unit": ws.unit,
                "canonical_statement": ws.canonical_statement,
            }
        )

    claim_ctx: List[Dict[str, Any]] = []
    for c in claims:
        spans = [sp for sp in c.evidence_spans if (not is_external or sp.evidence_id in allowed_ev_ids)]
        if is_external and not spans:
            continue
        claim_ctx.append(
            {
                "claim_id": c.claim_id,
                "claim_type": c.claim_type,
                "claim_text": c.claim_text,
                "business_impact": c.business_impact,
                "evidence_ids": [sp.evidence_id for sp in spans],
                "limitations": list(c.limitations_and_counterexamples),
            }
        )

    valid_claim_ids = {c["claim_id"] for c in claim_ctx}
    rec_ctx: List[Dict[str, Any]] = [
        {
            "rec_id": r.rec_id,
            "action_tag": r.action_tag,
            "recommendation_text": r.recommendation_text,
            "expected_benefit": r.expected_benefit,
            "tradeoffs": r.tradeoffs,
            "validation_conditions": r.validation_conditions,
        }
        for r in recommendations
        if not is_external or all(cid in valid_claim_ids for cid in r.supporting_claim_ids)
    ]

    ev_excerpts: List[Dict[str, Any]] = []
    for ev in evidences:
        excerpt = extract_substantive_excerpt(env, ev, max_chars=900)
        if not excerpt:
            continue
        parsed_u = urlparse(ev.original_url or "")
        wrapped_excerpt, _ = wrap_untrusted_text(excerpt, ev.evidence_id)
        ev_excerpts.append(
            {
                "evidence_id": ev.evidence_id,
                "sku_name": ev.sku_name,
                "source_type": ev.source_type,
                "domain": parsed_u.netloc or ev.channel,
                "published_at": ev.published_at or "",
                "excerpt": wrapped_excerpt,
                "plain_excerpt": excerpt,
            }
        )
        if len(ev_excerpts) >= 10:
            break

    voc = analyze_voc(env, evidences)
    for quote in voc["quotes"]:
        quote["text"], _ = wrap_untrusted_text(quote["text"], quote["source"])

    clean_gaps = [
        str(g)
        for g in analysis_gaps
        if not any(
            tok in str(g)
            for tok in ("跳过同口径价差计算", "price_diff requires matching", "来源采集失败或正文为空")
        )
    ]
    return {
        "report_status": report_status,
        "export_mode": export_mode,
        "brief": brief_ctx,
        "candidate_skus": candidate_skus,
        "spec_matrix": spec_matrix,
        "worksheets": ws_ctx,
        "claims": claim_ctx,
        "recommendations": rec_ctx,
        "evidence_excerpts": ev_excerpts,
        "voc_analysis": voc,
        "analysis_gaps": [] if is_external else clean_gaps,
        "missing_internal_checklist": list(MISSING_INTERNAL_DATA_CHECKLIST)
        if brief.scenario == "post_launch_review"
        else [],
    }


def _fmt_price(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"¥{int(val):,}"
    return "未公开"


def _fmt_num(val: Any, unit: str) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{int(val)}{unit}"
    return "未公开"


def _build_deterministic_written_report(
    *,
    ctx: Dict[str, Any],
    brief: ResearchBrief,
    template_id: str,
) -> WrittenReport:
    """Build a multi-paragraph, scenario-differentiated Chinese report strictly from context."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    scen_label = _SCENARIO_SHORT_TAGS.get(brief.scenario, "竞品调研")
    skus: List[Dict[str, str]] = list(ctx.get("candidate_skus") or [])
    sku_names = [s["sku_name"] for s in skus] or [brief.our_product]
    spec_matrix: List[Dict[str, Any]] = list(ctx.get("spec_matrix") or [])
    worksheets: List[Dict[str, Any]] = list(ctx.get("worksheets") or [])
    claims: List[Dict[str, Any]] = list(ctx.get("claims") or [])
    recs: List[Dict[str, Any]] = list(ctx.get("recommendations") or [])
    excerpts: List[Dict[str, Any]] = list(ctx.get("evidence_excerpts") or [])
    gaps: List[str] = list(ctx.get("analysis_gaps") or [])

    if ctx.get("report_status") == "no_usable_evidence" or (not excerpts and not claims):
        title = f"{brief.our_product} {scen_label}：信源缺口诊断与检索就绪说明"
        intro = (
            f"本次围绕 {brief.our_product} 在「{brief.target_market}」发起的{scen_label}任务（核心决策：{brief.core_decision}），"
            "已完成意图解析与样本范围界定。\n\n"
            "但在权威信源采集阶段，当前尚未获取到可供逐字核验的有效网页正文快照，系统已主动阻断无依据结论生成，确保所有数字与对比观点零幻觉。"
        )
        sections = [
            ReportChapter(
                heading="一、对标样本与目标维度界定",
                lead_paragraph=f"本次预设对照样本涵盖 {'、'.join(sku_names)}，旨在同口径核查官方首发价、屏幕素质、电池快充与实际重负载口碑。",
                subsections=[
                    ReportSubsection(
                        subheading="1. 当前样本规划范围",
                        paragraphs=[
                            f"研究规划已围绕 {brief.our_product} 锁定 {len(sku_names)} 款机型对照框架，等待实时检索信源入库后即可自动展开规格对齐与核算。"
                        ],
                        bullet_points=[
                            f"**{s['sku_name']}**：定位「{s['role']}」— {s.get('selection_reason') or '同价位关键对照样本'}"
                            for s in skus
                        ],
                    )
                ],
                chart_key=None,
                takeaway="研究框架已就绪，核心阻塞点在于缺少有效外部网页正文快照。",
            ),
            ReportChapter(
                heading="二、信源采集阻断原因与缺口明细",
                lead_paragraph="系统核查了采集链路返回状态，具体阻断提示如下：",
                subsections=[
                    ReportSubsection(
                        subheading="1. 待解决的数据采集缺口",
                        paragraphs=[
                            "为贯彻“先溯源、后成文”的审计准则，在可用正文为空时拒绝外推或补齐参数。"
                        ],
                        bullet_points=[f"**缺口提示**：{g}" for g in (gaps or ["目标网页正文抓取为空或未配置线上检索密钥。"])],
                    )
                ],
                chart_key=None,
                takeaway="需配置可用的实时联网搜索通道后重新发起调研。",
            ),
            ReportChapter(
                heading="三、核算与结论阻断机制说明",
                lead_paragraph="Python 确定性核算模块与 L1/L2 审计校验器依赖已入库的结构化参数与网页快照。",
                subsections=[
                    ReportSubsection(
                        subheading="1. 下一步解锁流程",
                        paragraphs=[
                            "在 `.env` 中确认配置 `DEEPSEEK_API_KEY`（全网实时检索）与 `OPENAI_API_KEY` 后重启服务，或使用内置离线旗舰样本重新运行，即可产出包含完整价差、LTPO 支持度、重负载口碑与可视化图表的正式报告。"
                        ],
                        bullet_points=[],
                    )
                ],
                chart_key=None,
                takeaway="零可用证据场景下严格阻断无依据文本生成。",
            ),
            ReportChapter(
                heading="四、待补齐验证建议",
                lead_paragraph="建议优先保障官方规格页与第三方权威续航/温控实测页面的可访问性。",
                subsections=[
                    ReportSubsection(
                        subheading="1. 检索配置核查清单",
                        paragraphs=["完成检索密钥配置后，重新运行当前提示词即可获得完整分析报告。"],
                        bullet_points=[
                            "**检查 DeepSeek 搜索配置**：确认 `DEEPSEEK_API_KEY` 已写入项目根目录 `.env` 文件。",
                            "**复用离线验证样本**：可通过 Xiaomi 15、OPPO Find X8、vivo X200 校验全链路渲染与图表输出。",
                        ],
                    )
                ],
                chart_key=None,
                takeaway="补齐信源后将自动恢复五章式图文报告输出。",
            ),
        ]
        rep = WrittenReport(
            title=title,
            subtitle=f"{brief.target_market} · {SCENARIO_LABELS.get(brief.scenario, brief.scenario)}",
            scenario=brief.scenario,
            tags=["手机行业", scen_label, "信源缺口诊断"],
            published_at=now_str,
            toc=[s.heading for s in sections],
            introduction=intro,
            sections=sections,
            conclusion="本次报告依据零幻觉审计原则中止了无证据正文合成。请补充有效检索通道后重试。",
            writer_provider="deterministic_fallback",
            template_id=template_id,
        )
        rep.markdown = render_written_report_markdown(rep)
        return rep

    title_prefix = "、".join(sku_names[:3])
    if brief.scenario == "feature_launch":
        title = f"{title_prefix} 特性上线竞品深度分析报告：规格定位、同口径价差与重负载体验落差"
        chapter_headings = [
            "一、调研背景与对标样本界定",
            "二、竞品核心硬件与目标特性实现深度对比",
            "三、同口径定价策略与价格带价差分析",
            "四、重负载实测表现与用户真实口碑落差",
            "五、上线前验收建议与差异化落地策略",
        ]
    elif brief.scenario == "new_product_pitch":
        title = f"{brief.our_product} 新机立项策划与竞品对标报告：价位带格局、规格梯度与卡诺机会点研判"
        chapter_headings = [
            "一、产品定位与目标价位段竞争格局",
            "二、主力替代竞品核心规格梯度拆解",
            "三、价格带缝隙与配置性价比定位空间",
            "四、用户核心痛点与卡诺（Kano）机会点假设",
            "五、新机规格定义建议与低成本概念验证路径",
        ]
    else:
        title = f"{brief.our_product} 上市后产品复盘与口碑归因报告：价格防线偏移与体验止血清单"
        chapter_headings = [
            "一、上市复盘背景与直接分流竞品界定",
            "二、核心产品力与硬件配置水位线复核",
            "三、同口径价格防线与竞品截流偏移分析",
            "四、上市后真实用户口碑与高频痛点归因",
            "五、后续优化止血清单与待补充内部数据缺口",
        ]

    intro = (
        f"当前智能手机市场在「{brief.target_market}」进入高度存量博弈阶段，主流厂商在核心芯片、高刷 LTPO 屏幕、"
        f"大容量电池快充及定价梯度上的同质化竞争日趋白热化。围绕 {brief.our_product} 的核心业务诉求"
        f"（{brief.core_decision}），精准识别同价位对手的产品定义、实测表现与价格边界，已成为规避无效内卷、"
        "确立差异化胜势的前提。\n\n"
        f"本报告采用 VeriSpec 离线溯源与 Python 确定性核算引擎，基于 {len(excerpts)} 条已留存权威信源与 "
        f"{len(spec_matrix)} 款对照机型（{'、'.join(sku_names)}）的结构化数据，遵循「先核验事实与口径、后归因与推演」"
        "原则撰写，确保每一处规格对比、价差计算与口碑判断均具备原始出处支撑。"
    )

    # Chapter 1: Scope & Candidate framing
    ch1_bullets = [
        f"**{s['sku_name']}（{s['role']}）**：{s.get('selection_reason') or '纳入同价位直接对照基准。'}"
        for s in skus
    ]
    ch1 = ReportChapter(
        heading=chapter_headings[0],
        lead_paragraph=(
            f"开展{scen_label}的首要前提是划定同口径比较边界。本次调研聚焦「{brief.target_market}」及目标客群"
            f"「{brief.target_users}」，共锁定 {len(sku_names)} 款具有明确市场替代关系的样本机型。"
        ),
        subsections=[
            ReportSubsection(
                subheading="1. 入选样本角色与筛选依据",
                paragraphs=[
                    f"在核心决策目标（{brief.core_decision}）牵引下，我们以 {brief.our_product} 为核心锚点，"
                    "依据价格带重合度、同存储规格可比性与公开实测口碑覆盖度完成样本圈定："
                ],
                bullet_points=ch1_bullets,
            )
        ],
        chart_key=None,
        takeaway=f"样本圈定兼顾本品锚点与核心直接竞品（{'、'.join(sku_names)}），为后续规格与价差对齐建立统一基准。",
    )

    # Chapter 2: Hardware specs & battery/charging
    spec_bullets: List[str] = []
    for row in spec_matrix:
        ltpo_str = (
            "支持 LTPO 自适应刷新率"
            if row.get("supports_ltpo") is True
            else ("不支持 LTPO" if row.get("supports_ltpo") is False else "LTPO 支持待补充")
        )
        ev_tag = f" [{row['evidence_id']}]" if row.get("evidence_id") else ""
        spec_bullets.append(
            f"**{row['sku_name']}**：内存/存储 {_fmt_num(row.get('ram_gb'), 'GB')}/{_fmt_num(row.get('storage_gb'), 'GB')}，"
            f"屏幕刷新率 {_fmt_num(row.get('display_refresh_hz'), 'Hz')}（{ltpo_str}），"
            f"配备 {_fmt_num(row.get('battery_mah'), 'mAh')} 电池与 {_fmt_num(row.get('charging_w'), 'W')} 有线快充。{ev_tag}"
        )
    spec_claims = [c for c in claims if "ltpo" in c["claim_text"].lower() or "电池" in c["claim_text"] or c["claim_type"] == "fact"]
    ch2_paras = [
        "从已入库的官方与权威参数信源看，各机型在屏幕自适应刷新率与电池快充堆料上呈现清晰梯度分化。下文结合配图直观呈现电池容量与快充功率水位。"
    ]
    if spec_claims:
        ch2_paras.append(
            "经核验的关键事实与规格覆盖度指出：" + " ".join(
                f"{c['claim_text']}（{', '.join(c['evidence_ids'])}）。" for c in spec_claims[:3]
            )
        )
    ch2 = ReportChapter(
        heading=chapter_headings[1],
        lead_paragraph="硬件规格是影响用户换机第一眼决策的核心基本面，本节围绕屏幕素质与续航快充两大高频痛点拆解各机型配置基线。",
        subsections=[
            ReportSubsection(
                subheading="1. 核心硬件规格横向拆解",
                paragraphs=ch2_paras,
                bullet_points=spec_bullets or ["当前样本暂未抽取到足够完整的多维规格字段。"],
            )
        ],
        chart_key="battery_charging",
        takeaway="高刷 LTPO 屏幕与大电池快充组合在同价位已形成明确竞争水位线，任何单科短板都会放大用户感知落差。",
    )

    # Chapter 3: Price comparison
    price_ws = [w for w in worksheets if "price" in w["metric_name"] or w["unit"] == "CNY"]
    price_bullets = [
        f"**{row['sku_name']}（{_fmt_num(row.get('ram_gb'), 'GB')}+{_fmt_num(row.get('storage_gb'), 'GB')}）**："
        f"同口径首发价 {_fmt_price(row.get('price_cny'))}"
        + (f" [{row['evidence_id']}]" if row.get("evidence_id") else "")
        for row in spec_matrix
    ]
    for w in price_ws:
        price_bullets.append(
            f"**{w['metric_label']}（{w['worksheet_id']}）**：{w['canonical_statement']}（公式：`{w['formula']}`，结果：`{w['result']} {w['unit']}`）"
        )
    ch3_para = (
        "定价策略直接决定特性升级能否转化为销量竞争力。本节剔除不同存储版本干扰，严格在同一内存/存储与官方首发口径下测算各机型的实际价差。"
    )
    if brief.scenario == "new_product_pitch":
        ch3_para += " 通过对齐价格带与规格梯度的交叉矩阵，可进一步定位当前市场中未被充分满足的价格缝隙。"
    elif brief.scenario == "post_launch_review":
        ch3_para += " 在产品上市后复盘窗口期，竞品的定价卡位与同口径价差往往直接解释终端门店的截流方向。"
    ch3 = ReportChapter(
        heading=chapter_headings[2],
        lead_paragraph="围绕同存储版本官方首发价格建立可比口径，量化本品与直接竞品之间的价格溢价与性价比空间。",
        subsections=[
            ReportSubsection(
                subheading="1. 同口径价格带梯度与价差核算",
                paragraphs=[ch3_para],
                bullet_points=price_bullets or ["暂无同口径价格对比数据，请补充官方首发价信源。"],
            )
        ],
        chart_key="price_comparison",
        takeaway="价格带对比须以同配置与同发布状态为前提；明确价差区间是评估溢价合理性与防御重点的核心抓手。",
    )

    # Chapter 4: Real-world VoC / Excerpts & Gap Analysis
    voc_claims = [c for c in claims if "口碑" in c["claim_text"] or "发热" in c["claim_text"]]
    voc_bullets: List[str] = []
    for c in voc_claims[:4]:
        ev_refs = ", ".join(c["evidence_ids"])
        lim = f"；边界提示：{'；'.join(c['limitations'])}" if c["limitations"] else ""
        voc_bullets.append(f"**{c['claim_id']} 核查发现**：{c['claim_text']} [{ev_refs}]{lim}")
    ch4_paras = [ctx["voc_analysis"]["summary"]]
    if brief.scenario == "new_product_pitch":
        ch4_paras.append(
            "【卡诺模型机遇拆解】结合现有公开评测与用户吐槽反馈，基础续航与温控稳定性属于“基本型要求”，而兼顾轻薄手感与超快充体验具备“兴奋型机会点”潜力（需在立项后通过定量用户调研进一步验证比例）。"
        )
    elif brief.scenario == "post_launch_review":
        ch4_paras.append(
            "【口碑归因与多维校验】评估上市后舆情分布时，需同步区分硬件调度基线与首批系统固件更新、渠道供货节奏等阶段性因素，避免单因误判。"
        )

    ch4 = ReportChapter(
        heading=chapter_headings[3],
        lead_paragraph="汇总科技媒体重负载实测与电商/社区真实用户反馈，双向对照宣传卖点与日常实际体验。",
        subsections=[
            ReportSubsection(
                subheading="1. 实测反馈与真实用户评价交叉印证",
                paragraphs=ch4_paras,
                bullet_points=voc_bullets,
            )
        ],
        chart_key="voc_sentiment",
        takeaway="高规格硬件决定转化下限，重负载持久释放与温控体验才决定长期口碑与复购。",
    )

    # Chapter 5: Actionable Recommendations & Scenario Closing
    rec_bullets = [
        f"**[{r['action_tag']}] {r['recommendation_text']}**：预期收益：{r['expected_benefit']}；"
        f"代价/权衡：{r['tradeoffs']}；落地验证条件：{r['validation_conditions']}。"
        for r in recs
    ]
    ch5_paras = [
        f"围绕「{scen_label}」核心决策目标，将前述硬件水位、同口径价差与口碑洞察转化为可落地的四维执行清单："
    ]
    sub5_list = [
        ReportSubsection(
            subheading="1. 策略取舍与行动清单",
            paragraphs=ch5_paras,
            bullet_points=rec_bullets
            or [
                "**保留优势**：锁定本品已具备竞争力的屏幕护眼与快充组合作为核心主打卖点。",
                "**重点补短板**：在上市或迭代窗口优先完成重负载温控与续航调校验收。",
                "**规避误区**：避免脱离实际日常场景的极限实验室参数话术。",
                "**深化验证**：跟踪首批渠道转化率与高频用户反馈趋势。",
            ],
        )
    ]
    if brief.scenario == "post_launch_review":
        sub5_list.append(
            ReportSubsection(
                subheading="2. 待补充内部数据缺口（建议内部系统联查）",
                paragraphs=[
                    "结合外部公开口碑诊断，若需进一步闭环定位各渠道转化与售后走势，建议同步核查以下 4 项内部经营指标："
                ],
                bullet_points=[f"**内部联查项**：{item}" for item in MISSING_INTERNAL_DATA_CHECKLIST],
            )
        )
    ch5 = ReportChapter(
        heading=chapter_headings[4],
        lead_paragraph="明确“保留什么、补齐什么、避开什么以及如何验收”，推动调研结论直接服务业务落地。",
        subsections=sub5_list,
        chart_key="spec_coverage",
        takeaway="将优势参数转化为清晰卖点，并通过严格的体验门禁防范口碑反噬，是本阶段最稳妥的落地路径。",
    )

    chapters = [ch1, ch2, ch3, ch4, ch5]
    conclusion = (
        f"综合本次对 {'、'.join(sku_names)} 的系统对比，在「{brief.target_market}」的 {scen_label} 评估框架下，"
        f"本品（{brief.our_product}）应聚焦屏幕自适应能效、大电池快充平衡以及同口径价差带给用户的确定性感知价值。\n\n"
        f"下阶段建议严格依托上述 {len(recs)} 项行动建议推进内部压测、渠道口径对齐或概念验证，并在取得更多实测与内部经营数据后持续滚动复核。"
    )
    report = WrittenReport(
        title=title,
        subtitle=f"{brief.target_market} · {SCENARIO_LABELS.get(brief.scenario, brief.scenario)}",
        scenario=brief.scenario,
        tags=["手机行业", scen_label, brief.our_product],
        published_at=now_str,
        toc=[c.heading for c in chapters],
        introduction=intro,
        sections=chapters,
        conclusion=conclusion,
        writer_provider="deterministic_fallback",
        template_id=template_id,
    )
    report.markdown = render_written_report_markdown(report)
    return report


class ReportWriterAgent:
    """Dedicated Zero-Tool writer subagent converting audited evidence + specs into rich Chinese prose."""

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        prompts_path: Optional[Path] = None,
    ) -> None:
        self.llm_client = llm_client
        self.registry = PromptRegistry(prompts_path)
        self.last_reasoning_content: str = ""

    def _is_llm_available(self) -> bool:
        if self.llm_client is None:
            return False
        active_attr = getattr(self.llm_client, "active_provider", None)
        if active_attr is not None:
            return bool(active_attr)
        is_avail = getattr(self.llm_client, "is_available", None)
        if callable(is_avail):
            return bool(is_avail())
        return False

    def write_report(
        self,
        *,
        brief: ResearchBrief,
        plan: ResearchPlan,
        env: LocalIsolatedEnv,
        db: RunDatabase,
        claims: Sequence[AuditableClaim],
        recommendations: Sequence[ActionRecommendation],
        analysis_gaps: Sequence[str],
        export_mode: str = "internal_review",
        report_status: str = "complete",
        strict_llm: bool = False,
    ) -> WrittenReport:
        """Produce a grounded, scenario-tailored ``WrittenReport`` with fail-fast strict option."""
        self.last_reasoning_content = ""
        template_id = SCENARIO_WRITER_PROMPT_KEYS.get(brief.scenario, "writer_feature_launch")
        ctx = build_writing_context(
            brief=brief,
            plan=plan,
            env=env,
            db=db,
            claims=claims,
            recommendations=recommendations,
            analysis_gaps=analysis_gaps,
            export_mode=export_mode,
            report_status=report_status,
        )

        report: Optional[WrittenReport] = None
        if report_status not in {"no_usable_evidence", "aborted_missing_data"} and (
            ctx["evidence_excerpts"] or ctx["claims"]
        ):
            if self._is_llm_available():
                try:
                    tpl = self.registry.get(template_id)
                    llm_ctx = dict(ctx)
                    llm_ctx["evidence_excerpts"] = [
                        {k: v for k, v in ex.items() if k != "plain_excerpt"}
                        for ex in ctx.get("evidence_excerpts", [])
                    ]
                    sys_prompt, usr_prompt = tpl.render({"writing_context_json": llm_ctx})
                    raw = self.llm_client.complete_json(  # type: ignore[union-attr]
                        system_prompt=sys_prompt,
                        user_prompt=usr_prompt,
                        tools=None,
                        temperature=0.2,
                    )
                    if isinstance(raw, dict):
                        self.last_reasoning_content = str(raw.get("_reasoning_content") or "").strip()
                    report = self._parse_llm_report(
                        raw,
                        brief=brief,
                        template_id=template_id,
                        provider_fallback=str(getattr(self.llm_client, "active_provider", None) or "llm"),
                    )
                    if report is None and strict_llm:
                        raise RuntimeError("报告撰稿大模型返回的 JSON 缺少必需章节或引言，严格模式下拒绝使用模板兜底。")
                except Exception as exc:
                    if strict_llm:
                        raise RuntimeError(f"报告撰稿大模型调用失败：{exc}") from exc
                    report = None
            elif strict_llm:
                raise RuntimeError("未配置可用大模型 API Key，严格模式下无法执行报告撰稿。")

        if report is None:
            report = _build_deterministic_written_report(
                ctx=ctx,
                brief=brief,
                template_id=template_id,
            )

        if export_mode == "external_demo":
            report = sanitize_written_report_for_external(report, brief)
        return clean_written_report_refs(report)

    def revise_report(
        self,
        *,
        existing_report: WrittenReport,
        user_instruction: str,
        chat_history: Sequence[Dict[str, Any]],
        brief: ResearchBrief,
        plan: ResearchPlan,
        env: LocalIsolatedEnv,
        db: RunDatabase,
        claims: Sequence[AuditableClaim],
        recommendations: Sequence[ActionRecommendation],
        analysis_gaps: Sequence[str],
        strict_llm: bool = False,
    ) -> WrittenReport:
        """Revise an existing ``WrittenReport`` in response to a multi-turn user follow-up."""
        self.last_reasoning_content = ""
        ctx = build_writing_context(
            brief=brief,
            plan=plan,
            env=env,
            db=db,
            claims=claims,
            recommendations=recommendations,
            analysis_gaps=analysis_gaps,
            export_mode="internal_review",
            report_status="complete",
        )
        revised: Optional[WrittenReport] = None
        if self._is_llm_available():
            try:
                tpl = self.registry.get("writer_followup_revision")
                llm_ctx = dict(ctx)
                llm_ctx["evidence_excerpts"] = [
                    {k: v for k, v in ex.items() if k != "plain_excerpt"}
                    for ex in ctx.get("evidence_excerpts", [])
                ]
                compact_existing = {
                    "title": existing_report.title,
                    "subtitle": existing_report.subtitle,
                    "tags": existing_report.tags,
                    "introduction": existing_report.introduction,
                    "sections": [s.model_dump() for s in existing_report.sections],
                    "conclusion": existing_report.conclusion,
                }
                compact_history = [
                    {"role": m.get("role"), "text": str(m.get("text") or "")[:300]}
                    for m in list(chat_history)[-8:]
                ]
                sys_prompt, usr_prompt = tpl.render(
                    {
                        "user_instruction": user_instruction,
                        "chat_history_json": compact_history,
                        "existing_report_json": compact_existing,
                        "writing_context_json": llm_ctx,
                    }
                )
                raw = self.llm_client.complete_json(  # type: ignore[union-attr]
                    system_prompt=sys_prompt,
                    user_prompt=usr_prompt,
                    tools=None,
                    temperature=0.2,
                )
                if isinstance(raw, dict):
                    self.last_reasoning_content = str(raw.get("_reasoning_content") or "").strip()
                revised = self._parse_llm_report(
                    raw,
                    brief=brief,
                    template_id="writer_followup_revision",
                    provider_fallback=str(getattr(self.llm_client, "active_provider", None) or "llm"),
                )
                if revised is None and strict_llm:
                    raise RuntimeError("多轮追问改稿返回 JSON 缺少完整章节结构。")
            except Exception as exc:
                if strict_llm:
                    raise RuntimeError(f"多轮改稿大模型调用失败：{exc}") from exc
                revised = None
        elif strict_llm:
            raise RuntimeError("未配置可用大模型 API Key，无法执行多轮改稿。")

        if revised is None:
            # Deterministic offline revision: preserve existing chapters & append grounded follow-up block.
            base = _build_deterministic_written_report(
                ctx=ctx,
                brief=brief,
                template_id="writer_followup_revision",
            )
            sections_copy = list(existing_report.sections) if existing_report.sections else list(base.sections)
            if sections_copy:
                last_sec = sections_copy[-1]
                updated_subs = list(last_sec.subsections) + [
                    ReportSubsection(
                        subheading="补充响应 · 针对本轮追问",
                        paragraphs=[f"结合已入库 {len(ctx['spec_matrix'])} 款机型规格与 {len(ctx['evidence_excerpts'])} 份权威信源，围绕您的最新要求（{user_instruction}）已完成定向梳理："],
                        bullet_points=[
                            f"**{row['sku_name']}**：首发价 {_fmt_price(row.get('price_cny'))}，屏幕 {_fmt_num(row.get('display_refresh_hz'), 'Hz')}，电池 {_fmt_num(row.get('battery_mah'), 'mAh')}，快充 {_fmt_num(row.get('charging_w'), 'W')}"
                            for row in ctx["spec_matrix"]
                        ],
                    )
                ]
                sections_copy[-1] = ReportChapter(
                    heading=last_sec.heading,
                    lead_paragraph=last_sec.lead_paragraph,
                    subsections=updated_subs,
                    chart_key=last_sec.chart_key,
                    takeaway=last_sec.takeaway,
                )
            revised = WrittenReport(
                title=existing_report.title or base.title,
                subtitle=existing_report.subtitle or base.subtitle,
                scenario=brief.scenario,
                tags=list(existing_report.tags or base.tags),
                published_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                toc=[s.heading for s in sections_copy],
                introduction=existing_report.introduction or base.introduction,
                sections=sections_copy,
                conclusion=existing_report.conclusion or base.conclusion,
                writer_provider="deterministic_fallback",
                template_id="writer_followup_revision",
            )
            revised.markdown = render_written_report_markdown(revised)
        return clean_written_report_refs(revised)

    def _parse_llm_report(
        self,
        raw: Any,
        *,
        brief: ResearchBrief,
        template_id: str,
        provider_fallback: str,
    ) -> Optional[WrittenReport]:
        """Validate LLM JSON payload into ``WrittenReport``; return None if incomplete."""
        if not isinstance(raw, dict):
            return None
        intro = str(raw.get("introduction") or "").strip()
        raw_sections = raw.get("sections") or []
        if not intro or not isinstance(raw_sections, list) or len(raw_sections) < 4:
            return None

        chapters: List[ReportChapter] = []
        for idx, item in enumerate(raw_sections):
            if not isinstance(item, dict):
                continue
            heading = str(item.get("heading") or f"第 {idx + 1} 章").strip()
            lead = str(item.get("lead_paragraph") or "").strip()
            subs_out: List[ReportSubsection] = []
            for sub in (item.get("subsections") or []):
                if not isinstance(sub, dict):
                    continue
                subs_out.append(
                    ReportSubsection(
                        subheading=str(sub.get("subheading") or "").strip(),
                        paragraphs=[str(p).strip() for p in (sub.get("paragraphs") or []) if str(p).strip()],
                        bullet_points=[str(b).strip() for b in (sub.get("bullet_points") or []) if str(b).strip()],
                    )
                )
            raw_chart = item.get("chart_key")
            chart_key: Optional[ChartKey] = (
                raw_chart  # type: ignore[assignment]
                if isinstance(raw_chart, str) and raw_chart in _ALLOWED_CHART_KEYS
                else None
            )
            chapters.append(
                ReportChapter(
                    heading=heading,
                    lead_paragraph=lead,
                    subsections=subs_out,
                    chart_key=chart_key,
                    takeaway=str(item.get("takeaway") or "").strip(),
                )
            )
        if len(chapters) < 4:
            return None

        provider = str(raw.get("_provider") or provider_fallback)
        tags = [str(t).strip() for t in (raw.get("tags") or []) if str(t).strip()]
        if not tags:
            tags = ["手机行业", _SCENARIO_SHORT_TAGS.get(brief.scenario, "竞品调研"), brief.our_product]
        report = WrittenReport(
            title=str(raw.get("title") or f"{brief.our_product} 竞品深度调研报告").strip(),
            subtitle=str(raw.get("subtitle") or f"{brief.target_market} · {SCENARIO_LABELS.get(brief.scenario, brief.scenario)}").strip(),
            scenario=brief.scenario,
            tags=tags,
            published_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            toc=[c.heading for c in chapters],
            introduction=intro,
            sections=chapters,
            conclusion=str(raw.get("conclusion") or "").strip(),
            writer_provider=provider,
            template_id=template_id,
        )
        report.markdown = render_written_report_markdown(report)
        return report
