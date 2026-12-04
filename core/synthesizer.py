"""Multi-scenario deterministic + Zero-Tool LLM synthesizer and 5-part report section builder."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from core.db import RunDatabase
from core.env import LocalIsolatedEnv
from core.extractor import (
    DEFAULT_GAP_PHENOMENON_KEYWORDS,
    DEFAULT_GAP_SCENARIO_KEYWORDS,
    match_expectation_gap_review,
    wrap_untrusted_text,
)
from core.llm import LLMUnavailableError, StructuredLLMClient
from core.prompts import PromptRegistry
from core.rag import LocalHybridVocIndex
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    EvidenceRecord,
    EvidenceSpan,
    ResearchBrief,
    ResearchPlan,
)

SCENARIO_LABELS: Dict[str, str] = {
    "feature_launch": "功能上线评估（Feature Launch）",
    "new_product_pitch": "新产品立项策划（New Product Pitch）",
    "post_launch_review": "上市后产品复盘（Post-Launch Review）",
}

MISSING_INTERNAL_DATA_CHECKLIST: List[str] = [
    "单机型上市首月实际销量与分周销量趋势",
    "分渠道（官网/京东自营/线下）激活率与库存周转",
    "售后退货与差评归因明细（按硬件/散热/软件维度）",
    "官方调价、补贴政策及竞品缺货时间线",
]


def first_nonempty_line(env: LocalIsolatedEnv, record: EvidenceRecord) -> Optional[str]:
    """Safely extract the first non-empty line from a usable snapshot; return None if failed/empty."""
    if record.capture_status == "failed":
        return None
    try:
        text = env.read_text(record.plain_text_path)
    except FileNotFoundError:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _scenario_limitations(brief: ResearchBrief) -> List[str]:
    if brief.scenario == "new_product_pitch":
        return [
            "该分类为基于现有样本的初步假设，需后续定量用户调研验证。",
            "新机立项卡诺模型机会点参考：严禁在无实证数据时外推具体销量或转化率预测。",
        ]
    if brief.scenario == "post_launch_review":
        return [
            "上市后复盘替代解释提示：外部口碑与首发价对比之外，销量表现亦可能受渠道库存、官方调价节奏及 OTA 版本更新影响。",
            "上市后复盘数据边界声明：未接入内部销量及售后退货明细时，仅依托公开价格与实测口碑样本。",
        ]
    return []


def _collect_worksheet_spans(
    db: RunDatabase,
    env: LocalIsolatedEnv,
    evidence_ids: List[str],
) -> List[EvidenceSpan]:
    spans: List[EvidenceSpan] = []
    seen: set[str] = set()
    for ev_id in evidence_ids:
        if not ev_id or ev_id in seen:
            continue
        rec = db.get_evidence(ev_id)
        if rec is None:
            continue
        line = first_nonempty_line(env, rec)
        if line is None:
            continue
        seen.add(ev_id)
        spans.append(
            EvidenceSpan(
                evidence_id=rec.evidence_id,
                exact_quote=line,
                dom_locator="main > p:nth-child(1)",
            )
        )
    return spans


def _repair_failed_claims(
    brief: ResearchBrief,
    plan: ResearchPlan,
    db: RunDatabase,
    env: LocalIsolatedEnv,
    failed_claim_ids: List[str],
) -> Tuple[List[AuditableClaim], List[ActionRecommendation]]:
    existing = {c.claim_id: c for c in db.list_claims()}
    claims: List[AuditableClaim] = []
    voc_index = LocalHybridVocIndex(env)

    for cid, claim in existing.items():
        if cid not in failed_claim_ids:
            claims.append(claim)
            continue
        repaired = claim.model_copy(deep=True)
        repaired.claim_version += 1
        repaired.rewrite_count += 1
        last_err = repaired.error_memory[-1].truncated_stderr if repaired.error_memory else ""

        if repaired.claim_type == "metric" and repaired.worksheet_id:
            ws = db.get_worksheet(repaired.worksheet_id)
            if ws and ws.canonical_statement:
                note = f"（{ws.attribution_note}）" if ws.attribution_note else ""
                repaired.claim_text = (
                    f"针对 {brief.our_product} 定价与口径参考，同口径下{ws.canonical_statement}。{note}"
                )
        elif "BOM" in last_err:
            repaired.claim_text = (
                f"针对 {brief.our_product}，样本内硬件规格配置倾斜显示核心模组水位线差异（不反推 BOM 成本）。"
            )
        elif any(k in last_err for k in ("全行业", "所有机型", "收窄")):
            n_skus = len(plan.candidate_skus) or 3
            repaired.claim_text = (
                f"本次对比的 {n_skus} 款入选样本内存在特定场景体验风险，建议 {brief.our_product} 补充对应实测。"
            )
        elif "高频" in last_err or "分母" in last_err:
            repaired.claim_text = (
                f"单条或少数用户反馈提示重负载场景存在发热掉帧风险，建议 {brief.our_product} 补充对应场景实测。"
            )
            repaired.limitations_and_counterexamples.append(
                "尚缺去重后首月有效评论总分母，不可外推为高频发生率。"
            )
        elif "相反体验" in last_err or "limitations_and_counterexamples" in last_err:
            ce_hits = voc_index.search_counterexamples(
                scenario_terms=DEFAULT_GAP_SCENARIO_KEYWORDS,
                allowed_sensitivities=("public", "licensed"),
            )
            for h in ce_hits:
                repaired.limitations_and_counterexamples.append(
                    f"相反体验反例 [{h.chunk.evidence_id}]: {h.chunk.text}"
                )
        elif repaired.evidence_spans:
            rec = db.get_evidence(repaired.evidence_spans[0].evidence_id)
            if rec:
                plain = first_nonempty_line(env, rec)
                if plain:
                    repaired.evidence_spans[0].exact_quote = plain
                    repaired.claim_text = f"基于一手快照事实：{plain}"
        claims.append(repaired)
    return claims, db.list_recommendations()


def synthesize_scenario_deterministic(
    brief: ResearchBrief,
    plan: ResearchPlan,
    db: RunDatabase,
    env: LocalIsolatedEnv,
    failed_claim_ids: List[str],
) -> Tuple[List[AuditableClaim], List[ActionRecommendation]]:
    """Deterministic multi-scenario synthesizer strictly honoring confirmed sub-questions and worksheets."""
    if failed_claim_ids and db.list_claims():
        return _repair_failed_claims(brief, plan, db, env, failed_claim_ids)

    confirmed_sub_ids = {q["id"] for q in plan.sub_questions}
    evidences = db.list_evidence(exclude_internal=False)
    usable_specs = [
        (e, line)
        for e in evidences
        if e.source_type == "official_spec" and (line := first_nonempty_line(env, e)) is not None
    ]
    usable_reviews = [
        (e, line)
        for e in evidences
        if e.source_type in ("ecommerce_review", "community_post")
        and (line := first_nonempty_line(env, e)) is not None
    ]

    claims: List[AuditableClaim] = []
    scenario_lims = _scenario_limitations(brief)

    # 1. sq_spec
    if "sq_spec" in confirmed_sub_ids and usable_specs:
        first_spec, first_line = usable_specs[0]
        if brief.scenario == "new_product_pitch":
            spec_text = f"作为 {brief.our_product} 拟立项替代品基线规格参考：{first_line}"
            spec_impact = f"界定“{brief.core_decision}”的目标用户现用替代硬件水位线。"
        elif brief.scenario == "post_launch_review":
            spec_text = f"复盘阶段同档直接竞品硬件基准对照：{first_line}"
            spec_impact = f"核查 {brief.our_product} 在核心硬件维度相对同期分流竞品的配置位置。"
        else:
            spec_text = f"针对 {brief.our_product} 对照基准：{first_line}"
            spec_impact = f"为 {brief.core_decision} 建立同价位配置基准线。"
        claims.append(
            AuditableClaim(
                claim_id="claim_001",
                sub_question_id="sq_spec",
                claim_type="fact",
                claim_text=spec_text,
                business_impact=spec_impact,
                limitations_and_counterexamples=list(scenario_lims),
                evidence_spans=[
                    EvidenceSpan(
                        evidence_id=first_spec.evidence_id,
                        exact_quote=first_line,
                        dom_locator="main > p:nth-child(1)",
                    )
                ],
            )
        )

    # 2. sq_price
    ws_price = db.get_worksheet("ws_price_diff")
    if "sq_price" in confirmed_sub_ids and ws_price and ws_price.canonical_statement:
        spans = _collect_worksheet_spans(
            db, env, [str(inp["evidence_id"]) for inp in ws_price.input_records]
        )
        if spans:
            note_suffix = f"（{ws_price.attribution_note}）" if ws_price.attribution_note else ""
            if brief.scenario == "new_product_pitch":
                price_text = f"新机立项同口径价格带对比显示，{ws_price.canonical_statement}。{note_suffix}"
                price_impact = f"为 {brief.our_product} 划定目标价格带切入窗口与溢价容忍空间（禁止外推销量转化）。"
            elif brief.scenario == "post_launch_review":
                price_text = f"上市后同口径首发价防线复核显示，{ws_price.canonical_statement}。{note_suffix}"
                price_impact = f"评估 {brief.our_product} 相对同期分流竞品是否存在定价防线偏移。"
            else:
                price_text = f"同地区同渠道同价格口径下，{ws_price.canonical_statement}。{note_suffix}"
                price_impact = f"辅助 {brief.our_product} 评估高配 SKU 价差梯度。"
            claims.append(
                AuditableClaim(
                    claim_id="claim_002",
                    sub_question_id="sq_price",
                    claim_type="metric",
                    claim_text=price_text,
                    business_impact=price_impact,
                    worksheet_id=ws_price.worksheet_id,
                    limitations_and_counterexamples=list(scenario_lims),
                    evidence_spans=spans,
                )
            )

    # 3. sq_coverage
    ws_ltpo = db.get_worksheet("ws_ltpo_support")
    if "sq_coverage" in confirmed_sub_ids and ws_ltpo and ws_ltpo.canonical_statement:
        spans = _collect_worksheet_spans(
            db,
            env,
            [str(inp["evidence_id"]) for inp in ws_ltpo.input_records if inp.get("evidence_id")],
        )
        if spans:
            n_skus = len(plan.candidate_skus)
            if brief.scenario == "new_product_pitch":
                cov_text = f"Kano 基本属性假设（样本内统计）：{ws_ltpo.canonical_statement}。"
                cov_impact = (
                    f"评估 {brief.our_product} 立项门槛配置；该分类为基于现有样本的初步假设，需后续定量用户调研验证。"
                )
            elif brief.scenario == "post_launch_review":
                cov_text = f"上市复盘配置达标率对照显示，{ws_ltpo.canonical_statement}。"
                cov_impact = f"排查 {brief.our_product} 在同期 {n_skus} 款对照样本关键配置上是否处于劣势。"
            else:
                cov_text = f"样本内统计显示，{ws_ltpo.canonical_statement}。"
                cov_impact = f"确认入选 {n_skus} 款竞品中的核心特性水位线。"
            claims.append(
                AuditableClaim(
                    claim_id="claim_003",
                    sub_question_id="sq_coverage",
                    claim_type="metric",
                    claim_text=cov_text,
                    business_impact=cov_impact,
                    worksheet_id=ws_ltpo.worksheet_id,
                    limitations_and_counterexamples=list(scenario_lims),
                    evidence_spans=spans,
                )
            )

    # 4. sq_battery_gradient (enabled on new_product_pitch & post_launch_review)
    ws_bat = db.get_worksheet("ws_battery_gradient")
    if "sq_battery_gradient" in confirmed_sub_ids and ws_bat and ws_bat.canonical_statement:
        bat_spans = _collect_worksheet_spans(
            db,
            env,
            [str(inp["evidence_id"]) for inp in ws_bat.input_records if inp.get("evidence_id")],
        )
        if bat_spans:
            if brief.scenario == "new_product_pitch":
                bat_text = f"立项续航配置梯度参考：{ws_bat.canonical_statement}。"
                bat_impact = f"评估 {brief.our_product} 在新机定义阶段的电池容量取舍与差异化突破空间。"
            else:
                bat_text = f"上市后竞品续航规格复核：{ws_bat.canonical_statement}。"
                bat_impact = f"对照 {brief.our_product} 与同期分流竞品硬件电量配置差距。"
            claims.append(
                AuditableClaim(
                    claim_id="claim_005",
                    sub_question_id="sq_battery_gradient",
                    claim_type="metric",
                    claim_text=bat_text,
                    business_impact=bat_impact,
                    worksheet_id=ws_bat.worksheet_id,
                    limitations_and_counterexamples=list(scenario_lims),
                    evidence_spans=bat_spans,
                )
            )

    # 5. sq_gap
    if "sq_gap" in confirmed_sub_ids and usable_reviews:
        gap_q = next((q for q in plan.sub_questions if q["id"] == "sq_gap"), {})
        scen_kw = gap_q.get("scenario_keywords") or DEFAULT_GAP_SCENARIO_KEYWORDS
        phen_kw = gap_q.get("phenomenon_keywords") or DEFAULT_GAP_PHENOMENON_KEYWORDS

        voc_index = LocalHybridVocIndex(env)
        ce_hits = voc_index.search_counterexamples(
            scenario_terms=scen_kw,
            allowed_sensitivities=("public", "licensed"),
            top_k=2,
        )
        ce_notes = [
            f"相反体验反例 [{h.chunk.evidence_id}, platform={h.chunk.platform}]: {h.chunk.text}"
            for h in ce_hits
        ]

        ws_voc = db.get_worksheet("ws_voc_rate")
        if ws_voc and ws_voc.canonical_statement and ws_voc.input_records:
            matched_ids = ws_voc.input_records[0].get("evidence_ids", [])
            spans = []
            for ev_id in matched_ids:
                rec = db.get_evidence(str(ev_id))
                if rec:
                    plain = env.read_text(rec.plain_text_path)
                    hit_line = match_expectation_gap_review(
                        plain, scenario_keywords=scen_kw, phenomenon_keywords=phen_kw
                    )
                    if hit_line:
                        spans.append(
                            EvidenceSpan(
                                evidence_id=rec.evidence_id,
                                exact_quote=hit_line,
                                dom_locator="main > p:nth-child(1)",
                            )
                        )
            if spans:
                limitations = ce_notes or [
                    "当前统计限定于已去重样本窗口内，不同游戏负载与室温环境可能影响感知。"
                ]
                limitations.extend(scenario_lims)
                if brief.scenario == "new_product_pitch":
                    voc_text = f"基于现有口碑去重分母统计，{ws_voc.canonical_statement}，可作为 Kano 兴奋点/痛点改善候选方向。"
                elif brief.scenario == "post_launch_review":
                    voc_text = f"上市后去重评论分母核查显示，{ws_voc.canonical_statement}，反映外部高负载体验偏差。"
                else:
                    voc_text = (
                        f"结合去重后有效评论分母统计，{ws_voc.canonical_statement}，"
                        f"建议 {brief.our_product} 在上线前强化重负载稳帧温控。"
                    )
                claims.append(
                    AuditableClaim(
                        claim_id="claim_004",
                        sub_question_id="sq_gap",
                        claim_type="metric",
                        claim_text=voc_text,
                        business_impact=f"直接量化“{brief.core_decision}”的宣传与体验落差比例。",
                        worksheet_id=ws_voc.worksheet_id,
                        limitations_and_counterexamples=limitations,
                        evidence_spans=spans,
                    )
                )
        else:
            matched_rev: Optional[Tuple[EvidenceRecord, str]] = None
            for rev, _ in usable_reviews:
                plain = env.read_text(rev.plain_text_path)
                hit_line = match_expectation_gap_review(
                    plain, scenario_keywords=scen_kw, phenomenon_keywords=phen_kw
                )
                if hit_line is not None:
                    matched_rev = (rev, hit_line)
                    break

            if matched_rev is not None:
                rev, rev_line = matched_rev
                if brief.scenario == "new_product_pitch":
                    gap_text = (
                        f"单条用户反馈提示重负载高刷场景存在发热/掉帧痛点，拟立项产品 {brief.our_product} 可将其纳入 Kano 兴奋点低成本验证假设。"
                    )
                    gap_impact = f"辅助 {brief.our_product} 评估立项差异化卖点（禁止据此直接预测转化率）。"
                elif brief.scenario == "post_launch_review":
                    gap_text = (
                        f"单条用户反馈提示重负载场景存在发热或掉帧抱怨，为 {brief.our_product} 上市后体验偏差候选外部诱因之一。"
                    )
                    gap_impact = f"协助“{brief.core_decision}”区分外部体验短板与内部渠道/备货因素。"
                else:
                    gap_text = (
                        f"单条用户反馈提示在重负载场景下可能存在发热或掉帧风险，"
                        f"建议 {brief.our_product} 在上线前补充对应场景实测。"
                    )
                    gap_impact = f"直接服务于“{brief.core_decision}”的上线验收清单制定。"

                limitations = [
                    "当前仅依据单条典型评论例证，尚未统计去重后首月总有效评论分母，不可外推为高频现象。",
                    *ce_notes,
                    *scenario_lims,
                ]
                claims.append(
                    AuditableClaim(
                        claim_id="claim_004",
                        sub_question_id="sq_gap",
                        claim_type="inference",
                        claim_text=gap_text,
                        business_impact=gap_impact,
                        limitations_and_counterexamples=limitations,
                        evidence_spans=[
                            EvidenceSpan(
                                evidence_id=rev.evidence_id,
                                exact_quote=rev_line,
                                dom_locator="main > p:nth-child(1)",
                            )
                        ],
                    )
                )

    if not claims:
        return [], []

    claims_by_sub = {c.sub_question_id: c for c in claims}
    recs: List[ActionRecommendation] = []
    if brief.scenario == "new_product_pitch":
        support_ids = [c.claim_id for c in claims]
        recs.append(
            ActionRecommendation(
                rec_id="rec_001",
                action_tag="Investigate",
                recommendation_text=(
                    f"针对拟立项产品 {brief.our_product}（目标：{brief.core_decision}），"
                    "先开展 120Hz LTPO 基础配置与重负载散热差异化的低成本原型/用户定量调研验证，暂不做无依据销量转化预测。"
                ),
                supporting_claim_ids=support_ids,
                expected_benefit="降低新机立项定义错配与盲目堆料风险，锁定清晰价格带切入点。",
                tradeoffs="需前置 1–2 周完成样机热功耗标定与定量调研。",
                validation_conditions="完成同价位替代竞品横评验证与 Kano 属性定量问卷校准。",
            )
        )
    elif brief.scenario == "post_launch_review":
        support_ids = [c.claim_id for c in claims]
        recs.append(
            ActionRecommendation(
                rec_id="rec_001",
                action_tag="Investigate",
                recommendation_text=(
                    f"针对上市复盘主体 {brief.our_product}（目标：{brief.core_decision}），"
                    "建议立即对齐内部首月分周销量、激活率与退货归因数据，同时排查重负载温控策略的 OTA 优化空间。"
                ),
                supporting_claim_ids=support_ids,
                expected_benefit="厘清外部竞品挤压与内部体验/渠道因子的真实权重，避免误判调价或改版方向。",
                tradeoffs="需联动营销、渠道与研发提取内部经营及售后数据。",
                validation_conditions="补齐上市首月内部销量/退货时间线并完成重负载 OTA 前后帧率复测。",
            )
        )
    elif "sq_gap" in claims_by_sub:
        support_ids = [c.claim_id for c in claims if c.sub_question_id in {"sq_spec", "sq_gap"}]
        recs.append(
            ActionRecommendation(
                rec_id="rec_001",
                action_tag="Improve",
                recommendation_text=(
                    f"针对 {brief.our_product}（目标：{brief.core_decision}），"
                    "首版上线前应纳入重负载 30 分钟稳帧与温控验收项。"
                ),
                supporting_claim_ids=support_ids,
                expected_benefit="降低高刷参数领先但重负载体验翻车的口碑落差风险。",
                tradeoffs="可能小幅增加首版温控调优与测试周期。",
                validation_conditions="完成同环境 30 分钟重负载帧率抖动与背温实测。",
            )
        )
    elif "sq_price" in claims_by_sub:
        recs.append(
            ActionRecommendation(
                rec_id="rec_001",
                action_tag="Keep",
                recommendation_text=(
                    f"针对 {brief.our_product}（目标：{brief.core_decision}），"
                    "建议结合已核验的同口径版本价差底稿评估本品高配 SKU 价差梯度。"
                ),
                supporting_claim_ids=[claims_by_sub["sq_price"].claim_id],
                expected_benefit="使本品版本阶梯定价有可追溯的同口径竞品锚点。",
                tradeoffs="多变量同时变化时不可单独折算单一硬件溢价。",
                validation_conditions="锁定相同地区、渠道与发售窗口再次核对最终定价。",
            )
        )
    else:
        first_claim = claims[0]
        recs.append(
            ActionRecommendation(
                rec_id="rec_001",
                action_tag="Investigate",
                recommendation_text=(
                    f"针对 {brief.our_product}（目标：{brief.core_decision}），"
                    f"建议基于已核验子问题结论（{first_claim.sub_question_id}）制定下一步专项验证。"
                ),
                supporting_claim_ids=[first_claim.claim_id],
                expected_benefit="确保后续产品决策可追溯到本次确认的分析范围。",
                tradeoffs="当前范围已裁剪部分维度，需另行立项补充其余指标。",
                validation_conditions="确认后续补充样本与可比口径一致。",
            )
        )
    return claims, recs


def build_evidence_digest(
    plan: ResearchPlan,
    db: RunDatabase,
    env: LocalIsolatedEnv,
) -> Dict[str, Any]:
    """Build an opaque-ID, injection-wrapped summary for Zero-Tool LLM claim synthesis."""
    ev_items: List[Dict[str, Any]] = []
    for rec in db.list_evidence(exclude_internal=False):
        first_line = first_nonempty_line(env, rec)
        if first_line is None:
            continue
        wrapped, _nonce = wrap_untrusted_text(first_line)
        ev_items.append(
            {
                "evidence_id": rec.evidence_id,
                "sku_name": rec.sku_name,
                "source_type": rec.source_type,
                "channel": rec.channel,
                "price_type": rec.price_type,
                "exact_quote": first_line,
                "wrapped_excerpt": wrapped,
            }
        )

    ws_items: List[Dict[str, Any]] = []
    for wid in ("ws_price_diff", "ws_ltpo_support", "ws_battery_gradient", "ws_voc_rate"):
        ws = db.get_worksheet(wid)
        if ws is None:
            continue
        ws_items.append(
            {
                "worksheet_id": ws.worksheet_id,
                "metric_name": ws.metric_name,
                "canonical_statement": ws.canonical_statement,
                "result": ws.result,
                "unit": ws.unit,
                "attribution_note": ws.attribution_note,
            }
        )

    voc_index = LocalHybridVocIndex(env)
    ce_hits = voc_index.search_counterexamples(
        scenario_terms=DEFAULT_GAP_SCENARIO_KEYWORDS,
        allowed_sensitivities=("public", "licensed"),
        top_k=3,
    )
    return {
        "candidate_skus": plan.candidate_skus,
        "evidence": ev_items,
        "worksheets": ws_items,
        "counterexamples": [
            {"evidence_id": h.chunk.evidence_id, "platform": h.chunk.platform, "text": h.chunk.text}
            for h in ce_hits
        ],
    }


def _is_grounded_llm_claim(
    claim: AuditableClaim,
    confirmed_sub_ids: set[str],
    db: RunDatabase,
    env: LocalIsolatedEnv,
) -> bool:
    if claim.sub_question_id not in confirmed_sub_ids or not claim.evidence_spans:
        return False
    for sp in claim.evidence_spans:
        rec = db.get_evidence(sp.evidence_id)
        if rec is None or rec.capture_status == "failed" or not sp.exact_quote:
            return False
        try:
            plain = env.read_text(rec.plain_text_path)
        except FileNotFoundError:
            return False
        if " ".join(sp.exact_quote.split()) not in " ".join(plain.split()):
            return False
    if claim.claim_type == "metric":
        if not claim.worksheet_id:
            return False
        ws = db.get_worksheet(claim.worksheet_id)
        if ws is None or not ws.canonical_statement:
            return False
        if " ".join(ws.canonical_statement.split()) not in " ".join(claim.claim_text.split()):
            return False
    return True


def synthesize_with_llm(
    brief: ResearchBrief,
    plan: ResearchPlan,
    db: RunDatabase,
    env: LocalIsolatedEnv,
    failed_claim_ids: List[str],
    *,
    llm_client: Optional[StructuredLLMClient] = None,
    rewritten_prompt: str = "",
    prompt_registry: Optional[PromptRegistry] = None,
) -> Tuple[List[AuditableClaim], List[ActionRecommendation], str, Optional[str]]:
    """Synthesize claims via Zero-Tool LLM when configured, safely grounded by deterministic fallback."""
    base_claims, base_recs = synthesize_scenario_deterministic(brief, plan, db, env, failed_claim_ids)
    if failed_claim_ids or llm_client is None or llm_client.active_provider is None or not base_claims:
        return base_claims, base_recs, "deterministic", None

    registry = prompt_registry or PromptRegistry()
    tpl = registry.get("claim_synthesis")
    digest = build_evidence_digest(plan, db, env)
    sys_p, user_p = tpl.render(
        {
            "scenario": brief.scenario,
            "rewritten_prompt": rewritten_prompt or brief.core_decision,
            "sub_questions_json": json.dumps(plan.sub_questions, ensure_ascii=False),
            "evidence_digest_json": json.dumps(digest, ensure_ascii=False),
        }
    )

    try:
        raw_out = llm_client.complete_json(
            system_prompt=sys_p,
            user_prompt=user_p,
            tools=None,
            temperature=0.0,
        )
    except (LLMUnavailableError, ValueError, TypeError):
        return base_claims, base_recs, "deterministic_fallback", None

    raw_claims = raw_out.get("claims")
    if not isinstance(raw_claims, list) or not raw_claims:
        return base_claims, base_recs, "deterministic_fallback", None

    confirmed_sub_ids = {str(q["id"]) for q in plan.sub_questions}
    scenario_lims = _scenario_limitations(brief)
    grounded_by_sub: Dict[str, AuditableClaim] = {}
    for item in raw_claims:
        if not isinstance(item, dict):
            continue
        try:
            candidate = AuditableClaim.model_validate(item)
        except Exception:
            continue
        if not _is_grounded_llm_claim(candidate, confirmed_sub_ids, db, env):
            continue
        for lim in scenario_lims:
            if lim not in candidate.limitations_and_counterexamples:
                candidate.limitations_and_counterexamples.append(lim)
        grounded_by_sub.setdefault(candidate.sub_question_id, candidate)

    if not grounded_by_sub:
        return base_claims, base_recs, "deterministic_fallback", None

    merged_claims: List[AuditableClaim] = []
    for base in base_claims:
        merged_claims.append(grounded_by_sub.get(base.sub_question_id, base))
    # Preserve unique claim IDs if LLM returned overlapping IDs across sub-questions.
    seen_cids: set[str] = set()
    final_claims: List[AuditableClaim] = []
    for idx, c in enumerate(merged_claims, start=1):
        if c.claim_id in seen_cids:
            c = c.model_copy(update={"claim_id": f"claim_{idx:03d}"})
        seen_cids.add(c.claim_id)
        final_claims.append(c)

    valid_cids = {c.claim_id for c in final_claims}
    final_recs: List[ActionRecommendation] = []
    raw_recs = raw_out.get("recommendations")
    if isinstance(raw_recs, list):
        for item in raw_recs:
            if not isinstance(item, dict):
                continue
            try:
                rec = ActionRecommendation.model_validate(item)
            except Exception:
                continue
            if rec.supporting_claim_ids and all(cid in valid_cids for cid in rec.supporting_claim_ids):
                final_recs.append(rec)
    if not final_recs:
        final_recs = base_recs

    exec_sum_raw = raw_out.get("executive_summary")
    exec_summary = str(exec_sum_raw).strip() if isinstance(exec_sum_raw, str) and exec_sum_raw.strip() else None
    provider = str(raw_out.get("_provider") or llm_client.active_provider or "llm")
    return final_claims, final_recs, provider, exec_summary


def build_report_sections(
    brief: ResearchBrief,
    plan: ResearchPlan,
    claims: List[AuditableClaim],
    recs: List[ActionRecommendation],
    gaps: List[str],
    *,
    export_mode: str = "internal_review",
    executive_summary: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the 5-part v2.1 report narrative: context -> comparison -> findings -> impact -> actions."""
    is_external = export_mode == "external_demo"
    business_context: Dict[str, Any] = {
        "our_product": brief.our_product,
        "scenario": brief.scenario,
        "scenario_label": SCENARIO_LABELS.get(brief.scenario, brief.scenario),
        "core_decision": brief.core_decision,
        "target_market": brief.target_market,
        "target_users": brief.target_users,
    }
    if not is_external:
        business_context["audience"] = brief.audience
        business_context["constraints"] = list(brief.constraints)

    comparison_set = [
        dict(item)
        for item in plan.candidate_skus
        if not (is_external and str(item.get("sku_name", "")).startswith("Internal_"))
    ]

    key_findings = [
        {
            "claim_id": c.claim_id,
            "sub_question_id": c.sub_question_id,
            "claim_type": c.claim_type,
            "claim_text": c.claim_text,
            "worksheet_id": c.worksheet_id,
        }
        for c in claims
    ]

    impact_details: Dict[str, Any] = {
        "items": [
            {
                "claim_id": c.claim_id,
                "business_impact": c.business_impact,
                "limitations": list(c.limitations_and_counterexamples),
            }
            for c in claims
        ]
    }
    if brief.scenario == "new_product_pitch":
        impact_details["scenario_focus"] = "替代品定位、价格带机会窗口与 Kano 初步假设验证（不含无实证销量预测）"
        impact_details["kano_hypothesis_disclaimer"] = (
            "该分类为基于现有样本的初步假设，需后续定量用户调研验证。"
        )
    elif brief.scenario == "post_launch_review":
        impact_details["scenario_focus"] = "外部竞品表现对照、替代解释梳理与内部销退数据缺口核查"
        impact_details["missing_internal_data_checklist"] = list(MISSING_INTERNAL_DATA_CHECKLIST)
    else:
        impact_details["scenario_focus"] = "特性上线门槛水位线、同口径价差与重负载验收清单项"

    next_actions = [
        {
            "rec_id": r.rec_id,
            "action_tag": r.action_tag,
            "recommendation_text": r.recommendation_text,
            "expected_benefit": r.expected_benefit,
            "tradeoffs": r.tradeoffs,
            "validation_conditions": r.validation_conditions,
            "publishable": r.publishable,
        }
        for r in recs
    ]

    return {
        "executive_summary": executive_summary
        or f"[{SCENARIO_LABELS.get(brief.scenario, brief.scenario)}] 围绕 {brief.our_product} 完成 {len(comparison_set)} 款样本对照，输出 {len(key_findings)} 条可审计结论与 {len(next_actions)} 项建议。",
        "business_context": business_context,
        "comparison_set": comparison_set,
        "key_findings": key_findings,
        "business_impact": impact_details,
        "next_actions": next_actions,
        "analysis_gaps": list(gaps),
    }
