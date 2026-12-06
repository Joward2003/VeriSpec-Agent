"""LangGraph primary workflow with SqliteSaver checkpoints, HITL interrupts, and Verifier gate."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict
from urllib.parse import urlparse

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from core.auditor_subagent import IndependentAuditorSubagent
from core.calculator import (
    ComparableConditionError,
    compute_sku_price_diff,
    compute_spec_range_summary,
    compute_voc_mention_rate,
    compute_within_sample_support,
)
from core.collector import (
    collect_and_parse_isolated,
    collect_target,
    ingest_html_snapshot,
)
from core.db import RunDatabase
from core.env import LocalIsolatedEnv, create_env_backend
from core.extractor import (
    DEFAULT_GAP_PHENOMENON_KEYWORDS,
    DEFAULT_GAP_SCENARIO_KEYWORDS,
    extract_specs_zero_tool,
)
from core.intent import (
    apply_clarification_answers,
    assign_scenario_candidate_skus,
    build_rewritten_prompt,
    build_scenario_sub_questions,
    is_hypothetical_concept_sku,
    normalize_scenario,
    recognize_and_rewrite_intent,
)
from core.llm import StructuredLLMClient, llm_stream_context
from core.rag import LocalHybridVocIndex
from core.research_agent import AutonomousResearchAgent
from core.runner_subagent import SandboxRunnerSubagent, compute_error_fingerprint
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    AuditTrailExport,
    ClarificationQuestion,
    ErrorTrace,
    ResearchBrief,
    ResearchPlan,
)
from core.search import AuthoritativeSourceSearcher
from core.synthesizer import (
    build_report_sections,
    synthesize_with_llm,
)
from core.synthesizer import (
    first_nonempty_line as _first_nonempty_line,
)
from core.synthesizer import (
    synthesize_scenario_deterministic as _default_synthesizer,
)
from core.verifier import (
    evaluate_recommendation_gate,
    is_claim_exportable,
    is_claim_publishable,
    verify_claim_level1,
)
from core.writer_agent import (
    ReportWriterAgent,
    sanitize_written_report_for_external,
)
from workbench.exporter import export_workbench_html
from workbench.office_exporter import export_report_docx, export_worksheets_xlsx


class SpecAuditState(TypedDict, total=False):
    """Typed LangGraph state; mutated only through deterministic Python validation."""

    run_id: str
    runs_root: str
    raw_request: str
    candidate_skus_hint: List[str]
    memory_hint: str
    rewritten_prompt: str
    intent_provider: str
    synthesis_provider: str
    writer_provider: str
    strict_llm: bool
    auto_publish_report: bool
    agent_trace: List[Dict[str, Any]]
    missing_required_items: List[Dict[str, Any]]
    executive_summary: Optional[str]
    written_report: Optional[Dict[str, Any]]
    report_sections: Dict[str, Any]
    brief: Dict[str, Any]
    intent_status: str  # "need_clarify" | "ready"
    plan: Dict[str, Any]
    plan_version: int
    plan_approved: bool
    plan_rejection_reason: Optional[str]
    plan_change_log: List[Dict[str, Any]]
    source_targets: List[Dict[str, Any]]
    comparable_conditions: Dict[str, str]
    evidence_ids: List[str]
    usable_evidence_ids: List[str]
    report_status: str  # "complete" | "partial_evidence" | "no_usable_evidence" | "plan_rejected"
    analysis_gaps: List[str]
    gap_records: List[Dict[str, Any]]
    worksheet_ids: List[str]
    voc_min_denominator_for_rate: int
    voc_platform: str
    voc_window: str
    voc_published_after: str
    voc_published_before: str
    voc_sample_scope: Dict[str, Any]
    voc_counterexamples: List[Dict[str, str]]
    allowed_source_types: List[str]
    allowed_domains: List[str]
    env_backend: str
    host_probe_path: Optional[str]
    isolation_meta: Dict[str, Any]
    supplementation_counts: Dict[str, int]
    max_supplementation_rounds: int
    pending_clues: List[Dict[str, Any]]
    discovered_clues: List[Dict[str, Any]]
    scope_expansion_requests: List[Dict[str, Any]]
    auditor_verdicts: List[Dict[str, Any]]
    enable_l2_auditor: bool
    claim_ids: List[str]
    recommendation_ids: List[str]
    failed_claim_ids: List[str]
    max_claim_rewrites: int
    report_version: int
    report_content_sha256: str
    draft_report_path: str
    draft_workbench_path: str
    draft_xlsx_path: str
    draft_docx_path: str
    published_report_path: str
    published_workbench_path: str
    published_xlsx_path: str
    published_docx_path: str
    audit_trail_path: str
    publish_rejected_reason: Optional[str]


def _resolve_env(
    state: SpecAuditState,
    env_factory: Optional[Callable[[SpecAuditState], LocalIsolatedEnv]] = None,
) -> Tuple[LocalIsolatedEnv, RunDatabase]:
    if env_factory is not None:
        env = env_factory(state)
    else:
        env = create_env_backend(
            run_id=state["run_id"],
            runs_root=state.get("runs_root", "data/runs"),
            env_backend=state.get("env_backend"),
        )
    return env, RunDatabase(env)


def _evaluate_clue_scope(
    clue: Dict[str, Any],
    brief: ResearchBrief,
    plan: ResearchPlan,
    comparable: Dict[str, str],
    state: SpecAuditState,
) -> Tuple[bool, List[str]]:
    """Deterministically verify whether a clue and all its supplemental_targets fit within
    the approved ResearchPlan (sub-question, candidate SKUs, market/region, authorized sources)."""
    violations: List[str] = []
    if clue.get("scope") == "out_of_scope":
        violations.append("线索显式标注为 out_of_scope。")
    if clue.get("requires_extra_budget") or clue.get("requires_paid_source"):
        violations.append("线索需要额外预算或付费数据源。")
    if clue.get("target_market") and str(clue["target_market"]) != brief.target_market:
        violations.append(
            f"目标市场 {clue['target_market']!r} 与已批准市场 {brief.target_market!r} 不一致。"
        )

    sq_id = str(clue.get("sub_question_id") or "")
    confirmed_sub_ids = {q["id"] for q in plan.sub_questions}
    if not sq_id or sq_id not in confirmed_sub_ids:
        violations.append(f"子问题 {sq_id!r} 不在已批准子问题集合 {sorted(confirmed_sub_ids)} 内。")

    confirmed_skus = {s["sku_name"] for s in plan.candidate_skus}
    expected_region = str(comparable.get("region", "CN")).upper()
    allowed_types = set(
        state.get("allowed_source_types")
        or ("official_spec", "lab_test", "ecommerce_review", "community_post", "internal_doc")
    )
    configured_domains = state.get("allowed_domains")
    if configured_domains is None:
        allowed_domains = {
            urlparse(str(target["original_url"])).hostname
            for target in state.get("source_targets", [])
        }
    else:
        allowed_domains = set(configured_domains)

    for st in clue.get("supplemental_targets") or []:
        ev_id = st.get("evidence_id", "<unknown>")
        st_sku = str(st.get("sku_name") or "")
        if st_sku not in confirmed_skus:
            violations.append(
                f"补充目标 {ev_id} 的机型 {st_sku!r} 不在已批准竞品清单 {sorted(confirmed_skus)} 内。"
            )

        prefix = st_sku.split("_", 1)[0].upper() if "_" in st_sku else ""
        inferred_reg = prefix if (len(prefix) == 2 and prefix.isalpha()) else expected_region
        st_region = str(st.get("region") or inferred_reg).upper()
        if st_region != expected_region:
            violations.append(
                f"补充目标 {ev_id} 的地区 {st_region!r} 超出已批准地区 {expected_region!r}。"
            )

        st_type = str(st.get("source_type") or "")
        if st_type not in allowed_types or st.get("authorized") is False or st.get("requires_payment"):
            violations.append(f"补充目标 {ev_id} 的来源类型未获授权或需额外付费 ({st_type!r})。")

        if st.get("sensitivity") not in ("public", "licensed", "internal_only"):
            violations.append(f"补充目标 {ev_id} 缺少合法 sensitivity 权限标签。")

        host = urlparse(str(st.get("original_url") or "")).hostname
        if not host or host not in allowed_domains:
            violations.append(f"补充目标 {ev_id} 的域名 {host!r} 不在授权白名单内。")

    return len(violations) == 0, violations


def _resolve_voc_sample_scope(
    state: SpecAuditState, plan: ResearchPlan
) -> Dict[str, Any]:
    """Build a single unified VOC filter & label specification so denominator filtering and
    worksheet labels can never drift apart."""
    gap_q = next((q for q in plan.sub_questions if q["id"] == "sq_gap"), {})
    raw_scope = dict(gap_q.get("voc_sample_scope") or state.get("voc_sample_scope") or {})

    active_skus = [s["sku_name"] for s in plan.candidate_skus]
    sku_names = list(raw_scope.get("sku_names") or active_skus)

    raw_platforms = raw_scope.get("platforms")
    if raw_platforms:
        platforms: Optional[List[str]] = [str(p) for p in raw_platforms]
    elif state.get("voc_platform"):
        platforms = [str(state["voc_platform"])]
    else:
        platforms = None

    pub_after = raw_scope.get("published_after") or state.get("voc_published_after")
    pub_before = raw_scope.get("published_before") or state.get("voc_published_before")
    sensitivities = tuple(raw_scope.get("allowed_sensitivities") or ("public", "licensed"))

    platform_label = ",".join(platforms) if platforms else "all_platforms"
    base_win = str(raw_scope.get("window_label") or state.get("voc_window") or "已采集样本窗")
    if pub_after or pub_before:
        date_span = f"{pub_after or '*'}..{pub_before or '*'}"
        window_label = f"{date_span} ({base_win})" if date_span not in base_win else base_win
    else:
        window_label = "已采集样本窗（未限定日期）"

    return {
        "sku_names": sku_names,
        "platforms": platforms,
        "published_after": str(pub_after) if pub_after else None,
        "published_before": str(pub_before) if pub_before else None,
        "allowed_sensitivities": sensitivities,
        "platform_label": platform_label,
        "window_label": window_label,
    }


def build_export_brief(brief: ResearchBrief, export_mode: str) -> Dict[str, Any]:
    """Project audience-appropriate brief fields; strip internal constraints & internal audience
    when exporting external_demo bundles."""
    if export_mode == "external_demo":
        return {
            "brief_id": brief.brief_id,
            "our_product": brief.our_product,
            "scenario": brief.scenario,
            "target_market": brief.target_market,
            "target_users": brief.target_users,
            "core_decision": brief.core_decision,
        }
    return brief.model_dump()


def build_export_gaps(gap_records: List[Dict[str, Any]], export_mode: str) -> List[str]:
    """Render gap messages scoped to the export audience so internal_only SKU names or IDs
    never appear in external_demo bundles."""
    out: List[str] = []
    for item in gap_records:
        if export_mode == "external_demo":
            pub_msg = item.get("public_message")
            if pub_msg:
                out.append(str(pub_msg))
        else:
            int_msg = item.get("internal_message")
            if int_msg:
                out.append(str(int_msg))
    return out


_VALID_SCENARIOS = {"feature_launch", "new_product_pitch", "post_launch_review"}


def build_specaudit_graph(
    *,
    checkpointer: Any = None,
    fetcher: Optional[Callable[[str], str]] = None,
    env_factory: Optional[Callable[[SpecAuditState], LocalIsolatedEnv]] = None,
    synthesizer_fn: Optional[
        Callable[
            [ResearchBrief, ResearchPlan, RunDatabase, LocalIsolatedEnv, List[str]],
            Tuple[List[AuditableClaim], List[ActionRecommendation]],
        ]
    ] = None,
    auditor_llm_callable: Optional[Callable[[str, Optional[List[Any]]], Dict[str, Any]]] = None,
    use_sandbox_script_check: bool = True,
    llm_client: Optional[StructuredLLMClient] = None,
    searcher: Optional[AuthoritativeSourceSearcher] = None,
    enable_html_workbench: bool = True,
    store: Any = None,
    progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Any:
    """Compile the SpecAudit LangGraph workflow with single-exit confluence through ``verifier``."""

    llm_impl = llm_client or StructuredLLMClient()
    searcher_impl = searcher or AuthoritativeSourceSearcher(llm_client=llm_impl)

    def _emit_progress(state: SpecAuditState, phase_text: str, **extra: Any) -> None:
        if progress_callback is None:
            return
        try:
            payload: Dict[str, Any] = {"phase_text": phase_text}
            payload.update(extra)
            progress_callback(str(state.get("run_id") or ""), payload)
        except Exception:
            pass

    _HEADING_SCAN_RE = re.compile(r'"heading"\s*:\s*"([^"]+)"')

    def _run_with_live_cot(
        state: SpecAuditState,
        *,
        step_id: str,
        title: str,
        base_phase: str,
        fn: Callable[[], Any],
    ) -> Any:
        if progress_callback is None:
            return fn()

        t0 = time.monotonic()
        last_r = ""
        r_done_emitted = False

        def _on_delta(delta: Dict[str, Any]) -> None:
            nonlocal last_r, r_done_emitted
            r_live = str(delta.get("reasoning_content") or "").strip()
            c_live = str(delta.get("content") or "").strip()
            if r_live:
                last_r = r_live
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if r_live and not c_live:
                _emit_progress(
                    state,
                    f"{base_phase}…",
                    trace_item={
                        "step_id": step_id,
                        "round": 0,
                        "step_type": "reasoning",
                        "status": "running",
                        "title": title,
                        "reasoning_content": r_live,
                        "tool_name": "",
                        "tool_args": {},
                        "code": "",
                        "command": "",
                        "stdout": "",
                        "stderr": "",
                        "exit_code": None,
                        "duration_ms": elapsed_ms,
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    },
                )
                return
            if c_live:
                headings = _HEADING_SCAN_RE.findall(c_live)
                phase_msg = f"正在撰写章节：{headings[-1]}…" if headings else f"{base_phase}…"
                if last_r and not r_done_emitted:
                    r_done_emitted = True
                    _emit_progress(
                        state,
                        phase_msg,
                        trace_item={
                            "step_id": step_id,
                            "round": 0,
                            "step_type": "reasoning",
                            "status": "success",
                            "title": title,
                            "reasoning_content": last_r,
                            "tool_name": "",
                            "tool_args": {},
                            "code": "",
                            "command": "",
                            "stdout": "",
                            "stderr": "",
                            "exit_code": 0,
                            "duration_ms": elapsed_ms,
                            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                    )
                else:
                    _emit_progress(state, phase_msg)

        with llm_stream_context(_on_delta):
            result = fn()
        if last_r:
            _emit_progress(
                state,
                f"{base_phase}…",
                trace_item={
                    "step_id": step_id,
                    "round": 0,
                    "step_type": "reasoning",
                    "status": "success",
                    "title": title,
                    "reasoning_content": last_r,
                    "tool_name": "",
                    "tool_args": {},
                    "code": "",
                    "command": "",
                    "stdout": "",
                    "stderr": "",
                    "exit_code": 0,
                    "duration_ms": int((time.monotonic() - t0) * 1000),
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
        return result

    def _get_env_and_db(state: SpecAuditState) -> Tuple[LocalIsolatedEnv, RunDatabase]:
        return _resolve_env(state, env_factory=env_factory)

    def intent_planner_node(state: SpecAuditState) -> Dict[str, Any]:
        brief_dict = dict(state.get("brief") or {})
        targets = list(state.get("source_targets") or [])
        raw_request = str(state.get("raw_request") or "").strip()
        required = ("our_product", "scenario", "core_decision")
        missing_required = [
            k
            for k in required
            if not brief_dict.get(k) or (k == "scenario" and brief_dict.get(k) not in _VALID_SCENARIOS)
        ]

        hint_skus: List[str] = []
        for t in targets:
            if t.get("sensitivity") == "internal_only":
                continue
            sku = str(t.get("sku_name") or "").strip()
            if sku and sku not in hint_skus:
                hint_skus.append(sku)
        for h in state.get("candidate_skus_hint") or []:
            hs = str(h or "").strip()
            if hs and hs not in hint_skus:
                hint_skus.append(hs)

        rewritten_prompt = str(state.get("rewritten_prompt") or "").strip()
        intent_provider = str(state.get("intent_provider") or "explicit_brief")
        focus_metrics: List[str] = []
        agent_trace: List[Dict[str, Any]] = list(state.get("agent_trace") or [])
        strict_mode = bool(state.get("strict_llm"))

        memory_hint = str(state.get("memory_hint") or "").strip()
        if raw_request or missing_required:
            recognize_ctx = dict(brief_dict)
            if targets:
                recognize_ctx["_skip_sku_clarification"] = True
            if memory_hint:
                recognize_ctx["memory_hint"] = memory_hint
            _emit_progress(state, "正在解析调研目标、对比机型与业务场景…")
            intent_res = _run_with_live_cot(
                state,
                step_id="intent_live_cot",
                title="意图识别与需求结构化 · 思维链",
                base_phase="正在思考调研目标与计划结构",
                fn=lambda: recognize_and_rewrite_intent(
                    raw_request or brief_dict.get("core_decision") or "",
                    existing_brief=recognize_ctx,
                    candidate_skus_hint=hint_skus,
                    llm_client=llm_impl,
                    fail_fast=strict_mode,
                ),
            )
            intent_provider = intent_res.provider_used
            focus_metrics = list(intent_res.focus_metrics)
            if intent_res.reasoning_content:
                agent_trace.append(
                    {
                        "round": 0,
                        "step_type": "reasoning",
                        "title": "意图识别与需求结构化 · 思维链",
                        "reasoning_content": intent_res.reasoning_content,
                        "tool_name": "",
                        "tool_args": {},
                        "code": "",
                        "command": "",
                        "stdout": intent_res.rewritten_prompt,
                        "stderr": "",
                        "exit_code": 0,
                        "duration_ms": 0,
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                )

            for _clarify_round in range(5):
                resolved_sc = brief_dict.get("scenario") or intent_res.scenario
                if resolved_sc == "new_product_pitch" and not (brief_dict.get("our_product") or intent_res.our_product):
                    intent_res.our_product = f"{intent_res.target_market or '目标价位段'}待定义新品"
                    intent_res.clarification_questions = [
                        q for q in intent_res.clarification_questions if q.field != "our_product"
                    ]
                    if not intent_res.clarification_questions and (
                        brief_dict.get("core_decision") or intent_res.core_decision
                    ):
                        intent_res.needs_clarification = False

                still_missing: List[str] = []
                if not (brief_dict.get("our_product") or intent_res.our_product):
                    still_missing.append("our_product")
                if resolved_sc not in _VALID_SCENARIOS:
                    still_missing.append("scenario")
                if not (brief_dict.get("core_decision") or intent_res.core_decision):
                    still_missing.append("core_decision")

                if not (intent_res.needs_clarification or still_missing):
                    break

                questions_by_field = {q.field: q for q in intent_res.clarification_questions}
                for mf in still_missing:
                    if mf not in questions_by_field:
                        if mf == "scenario":
                            questions_by_field[mf] = ClarificationQuestion(
                                field="scenario",
                                question="请选择本次调研的核心业务场景",
                                options=[
                                    "特性上市评估（对比卖点普及度、价差与体验落差）",
                                    "新机立项策划（对标配置梯度与机会点）",
                                    "上市后复盘（排查口碑问题与价格防线）",
                                ],
                                allow_custom=False,
                            )
                        elif mf == "our_product":
                            sku_choices: List[str] = []
                            for cand in intent_res.candidate_skus:
                                clean_cand = " ".join(str(cand or "").split())
                                if (
                                    clean_cand
                                    and clean_cand.lower() not in {"phonea", "phoneb", "phonec"}
                                    and clean_cand not in sku_choices
                                ):
                                    sku_choices.append(clean_cand)
                            if not sku_choices:
                                sku_choices = ["Xiaomi 15", "OPPO Find X8", "vivo X200"]
                            questions_by_field[mf] = ClarificationQuestion(
                                field="our_product",
                                question="请选择本次调研的基准机型",
                                options=sku_choices,
                                allow_custom=True,
                            )
                        else:
                            questions_by_field[mf] = ClarificationQuestion(
                                field="core_decision",
                                question="请补充本次需要重点回答的核心决策问题",
                                options=[],
                                allow_custom=True,
                            )

                clarify_fields = list(dict.fromkeys([*still_missing, *questions_by_field.keys()]))
                clarification = interrupt(
                    {
                        "type": "intent_clarification",
                        "missing_fields": clarify_fields,
                        "reason": intent_res.clarification_reason,
                        "message": intent_res.clarification_reason
                        or "请补充以下信息，以便精准生成调研报告",
                        "questions": [questions_by_field[f].model_dump() for f in clarify_fields],
                        "rewritten_prompt": intent_res.rewritten_prompt,
                    }
                )
                if isinstance(clarification, dict):
                    intent_res = apply_clarification_answers(intent_res, clarification)
                    for k, v in clarification.items():
                        if k == "candidate_skus" or v in (None, ""):
                            continue
                        if k == "scenario":
                            matched_sc = normalize_scenario(str(v))
                            if matched_sc is not None:
                                brief_dict["scenario"] = matched_sc
                        else:
                            brief_dict[k] = v

            for field_name in ("our_product", "scenario", "core_decision", "target_market", "target_users", "audience"):
                val = getattr(intent_res, field_name, None)
                if val and not brief_dict.get(field_name):
                    brief_dict[field_name] = val
            if not brief_dict.get("constraints") and intent_res.constraints:
                brief_dict["constraints"] = list(intent_res.constraints)
            rewritten_prompt = intent_res.rewritten_prompt
            for sku in intent_res.candidate_skus:
                if sku and sku not in hint_skus:
                    hint_skus.append(sku)

        if (
            not brief_dict.get("our_product")
            or brief_dict.get("scenario") not in _VALID_SCENARIOS
            or not brief_dict.get("core_decision")
        ):
            raise ValueError("Intent clarification incomplete: missing our_product, valid scenario, or core_decision.")

        brief = ResearchBrief(
            brief_id=brief_dict.get("brief_id", f"brief_{state['run_id']}"),
            our_product=str(brief_dict["our_product"]),
            scenario=brief_dict["scenario"],
            target_market=brief_dict.get("target_market", "目标价位段市场"),
            target_users=brief_dict.get("target_users", "主流换机用户"),
            core_decision=str(brief_dict["core_decision"]),
            audience=brief_dict.get("audience", "产品评审会（PM / MI）"),
            constraints=brief_dict.get("constraints", []),
        )

        # Build scenario-differentiated candidate SKU roles & auto-discover authoritative sources if needed.
        seen_skus: List[str] = []
        targets_auto_discovered = False
        if targets:
            for t in targets:
                sku = str(t["sku_name"])
                if sku not in seen_skus and t.get("sensitivity") != "internal_only":
                    seen_skus.append(sku)
            candidate_skus = assign_scenario_candidate_skus(
                brief.scenario, seen_skus, brief.our_product
            )
        else:
            ctx_str = f"{raw_request} {brief.core_decision}"
            real_hints = [
                s
                for s in hint_skus
                if not is_hypothetical_concept_sku(
                    s,
                    scenario=brief.scenario,
                    our_product=brief.our_product,
                    context_text=ctx_str,
                )
            ]
            our_is_concept = is_hypothetical_concept_sku(
                brief.our_product,
                scenario=brief.scenario,
                our_product=brief.our_product,
                context_text=ctx_str,
            )
            if our_is_concept and real_hints:
                candidate_names = list(real_hints)
            else:
                candidate_names = [brief.our_product, *hint_skus] if brief.our_product else list(hint_skus)
            for sku in candidate_names:
                if sku not in seen_skus:
                    seen_skus.append(sku)
            candidate_skus = assign_scenario_candidate_skus(
                brief.scenario, seen_skus, brief.our_product
            )
            if not rewritten_prompt:
                rewritten_prompt = build_rewritten_prompt(
                    raw_request=raw_request or brief.core_decision,
                    our_product=brief.our_product,
                    scenario=brief.scenario,
                    core_decision=brief.core_decision,
                    candidate_skus=seen_skus,
                    target_market=brief.target_market,
                    focus_metrics=focus_metrics,
                )
            if not (strict_mode and llm_impl.active_provider is not None):
                hits = searcher_impl.search(seen_skus, rewritten_prompt=rewritten_prompt)
                targets = searcher_impl.to_source_targets(hits)
                targets_auto_discovered = True

        if not rewritten_prompt:
            rewritten_prompt = build_rewritten_prompt(
                raw_request=raw_request or brief.core_decision,
                our_product=brief.our_product,
                scenario=brief.scenario,
                core_decision=brief.core_decision,
                candidate_skus=seen_skus,
                target_market=brief.target_market,
                focus_metrics=focus_metrics,
            )

        plan_version = int(state.get("plan_version") or 1)
        plan = ResearchPlan(
            plan_version=plan_version,
            brief_id=brief.brief_id,
            candidate_skus=candidate_skus,
            sub_questions=build_scenario_sub_questions(brief.scenario, focus_metrics=focus_metrics),
            approved=False,
        )
        out: Dict[str, Any] = {
            "brief": brief.model_dump(),
            "intent_status": "ready",
            "rewritten_prompt": rewritten_prompt,
            "intent_provider": intent_provider,
            "plan": plan.model_dump(),
            "plan_version": plan_version,
            "plan_approved": False,
            "plan_change_log": list(state.get("plan_change_log") or []),
            "max_claim_rewrites": int(state.get("max_claim_rewrites") or 2),
            "agent_trace": agent_trace,
        }
        if targets:
            out["source_targets"] = targets
        if targets_auto_discovered and not state.get("allowed_domains"):
            out["allowed_domains"] = searcher_impl.registry.all_allowed_domains()
        return out

    def plan_approval_node(state: SpecAuditState) -> Dict[str, Any]:
        plan = ResearchPlan.model_validate(state["plan"])
        change_log = list(state.get("plan_change_log") or [])
        targets = list(state.get("source_targets") or [])

        decision = interrupt(
            {
                "type": "plan_approval",
                "plan_version": plan.plan_version,
                "scenario": str((state.get("brief") or {}).get("scenario") or "feature_launch"),
                "brief": dict(state.get("brief") or {}),
                "plan": plan.model_dump(),
                "rewritten_prompt": state.get("rewritten_prompt", ""),
                "message": "请确认研究计划，或返回 modifications 修改竞品 SKU 与子问题维度。",
            }
        )

        # Require explicit boolean approved=True to advance; reject False or invalid payloads.
        if not isinstance(decision, dict) or decision.get("approved") is not True:
            reason = (
                decision.get("reason")
                if isinstance(decision, dict) and decision.get("reason")
                else (
                    "负责人已拒绝当前研究计划，流程终止且不执行下游采集与报告生成。"
                    if isinstance(decision, dict) and decision.get("approved") is False
                    else "无效的计划审批输入（必须显式提交 approved=true 才能继续）。"
                )
            )
            plan.approved = False
            return {
                "plan": plan.model_dump(),
                "plan_version": plan.plan_version,
                "plan_approved": False,
                "plan_rejection_reason": str(reason),
                "report_status": "plan_rejected",
                "plan_change_log": change_log,
                "source_targets": targets,
            }

        if decision.get("modifications"):
            mods = decision["modifications"]
            plan.plan_version += 1
            if "candidate_skus" in mods:
                plan.candidate_skus = mods["candidate_skus"]
                allowed_skus = {s["sku_name"] for s in plan.candidate_skus}
                targets = [
                    t
                    for t in targets
                    if t["sku_name"] in allowed_skus or t.get("sensitivity") == "internal_only"
                ]
            if "sub_questions" in mods:
                plan.sub_questions = mods["sub_questions"]
            change_log.append(
                {
                    "plan_version": plan.plan_version,
                    "reason": mods.get("reason", "负责人在中断点调整竞品或分析维度"),
                    "modifications": mods,
                }
            )
        elif decision.get("keep_sub_question_ids"):
            kept_ids = set(decision["keep_sub_question_ids"])
            filtered_sq = [q for q in plan.sub_questions if q["id"] in kept_ids]
            if filtered_sq and len(filtered_sq) < len(plan.sub_questions):
                plan.plan_version += 1
                plan.sub_questions = filtered_sq
                change_log.append(
                    {
                        "plan_version": plan.plan_version,
                        "reason": "负责人在确认窗口筛选了分析子问题",
                        "modifications": {"keep_sub_question_ids": sorted(kept_ids)},
                    }
                )

        plan.approved = True
        return {
            "plan": plan.model_dump(),
            "plan_version": plan.plan_version,
            "plan_approved": True,
            "plan_rejection_reason": None,
            "plan_change_log": change_log,
            "source_targets": targets,
        }

    def route_after_plan_approval(state: SpecAuditState) -> str:
        """Only explicitly approved plans advance to collector; rejected/invalid plans terminate."""
        return "collector" if state.get("plan_approved") is True else END

    def collector_node(state: SpecAuditState) -> Dict[str, Any]:
        _emit_progress(state, "正在准备隔离研究沙箱与检索目标…")
        env, db = _get_env_and_db(state)
        plan_version = int(state["plan_version"])

        # Idempotent execution check: skip re-ingesting if this (node, plan_version) already succeeded.
        prior = db.get_node_execution("collector", plan_version)
        if prior is not None:
            return {
                "evidence_ids": prior["evidence_ids"],
                "usable_evidence_ids": prior.get("usable_evidence_ids", prior["evidence_ids"]),
                "report_status": prior.get("report_status", "complete"),
                "gap_records": prior.get("gap_records", []),
                "analysis_gaps": prior.get("analysis_gaps", []),
                "isolation_meta": prior.get("isolation_meta", {"backend_kind": env.backend_kind}),
            }

        default_comparable = state.get(
            "comparable_conditions",
            {"region": "CN", "channel": "official_store", "price_type": "launch", "date": "2026-11-01"},
        )
        evidence_ids: List[str] = []
        usable_evidence_ids: List[str] = []
        gap_records: List[Dict[str, Any]] = list(state.get("gap_records") or [])
        isolation_meta: Dict[str, Any] = {"backend_kind": env.backend_kind}
        targets = list(state.get("source_targets", []))
        trace: List[Dict[str, Any]] = list(state.get("agent_trace") or [])
        missing_required_items: List[Dict[str, str]] = []
        updated_brief_override: Optional[Dict[str, Any]] = None

        if bool(state.get("strict_llm")) and llm_impl.active_provider is not None and not targets:
            brief_obj = ResearchBrief.model_validate(state["brief"])
            plan_obj = ResearchPlan.model_validate(state["plan"])
            max_rounds = min(3, max(1, int(state.get("max_supplementation_rounds") or 3)))
            prior_auto = db.get_node_execution("collector_research_done", plan_version)
            if prior_auto is not None:
                rounds_used = int(prior_auto.get("rounds_used") or 1)
                missing_required_items = list(prior_auto.get("missing_required_items") or [])
                collected_specs_map: Dict[str, Any] = dict(prior_auto.get("collected_specs") or {})
                trace = list(prior_auto.get("agent_trace") or trace)
            else:
                def _forward_research_progress(ev: Dict[str, Any]) -> None:
                    extra = {k: v for k, v in ev.items() if k != "phase_text"}
                    _emit_progress(state, str(ev.get("phase_text") or ""), **extra)

                auto_agent = AutonomousResearchAgent(
                    llm_client=llm_impl,
                    searcher=searcher_impl,
                    fetcher=fetcher,
                    progress_callback=(
                        _forward_research_progress if progress_callback is not None else None
                    ),
                )
                res_auto = auto_agent.run(
                    brief=brief_obj,
                    plan=plan_obj,
                    env=env,
                    db=db,
                    max_rounds=max_rounds,
                    strict_llm=True,
                )
                rounds_used = res_auto.rounds_used
                trace.extend(res_auto.agent_trace)
                missing_required_items = list(res_auto.missing_required_items)
                collected_specs_map = dict(res_auto.collected_specs)

            missing_required_items = [
                m
                for m in missing_required_items
                if not is_hypothetical_concept_sku(
                    str(m.get("sku_name") or ""),
                    scenario=brief_obj.scenario,
                    our_product=brief_obj.our_product,
                    context_text=brief_obj.core_decision,
                )
            ]

            real_plan_skus = [
                str(s.get("sku_name") or "").strip()
                for s in plan_obj.candidate_skus
                if str(s.get("sku_name") or "").strip()
                and not is_hypothetical_concept_sku(
                    str(s.get("sku_name") or "").strip(),
                    scenario=brief_obj.scenario,
                    our_product=brief_obj.our_product,
                    context_text=brief_obj.core_decision,
                )
            ]
            skus_with_any_spec = sum(1 for s in real_plan_skus if len(db.get_specs(s)) >= 1)
            skus_with_core_specs = sum(1 for s in real_plan_skus if len(db.get_specs(s)) >= 3)
            usable_ev_cnt = sum(
                1
                for rec in db.list_evidence(exclude_internal=False)
                if rec.capture_status != "failed" and _first_nonempty_line(env, rec) is not None
            )
            auto_proceed = bool(missing_required_items) and usable_ev_cnt > 0 and (
                (
                    brief_obj.scenario == "new_product_pitch"
                    and skus_with_any_spec >= min(2, max(1, len(real_plan_skus)))
                )
                or (
                    len(real_plan_skus) >= 3
                    and skus_with_core_specs >= max(2, (len(real_plan_skus) + 1) // 2)
                )
            )
            if auto_proceed:
                skipped_cnt = len(missing_required_items)
                for item in missing_required_items:
                    gap_records.append(
                        {
                            "code": "exploratory_auto_skip_missing",
                            "sensitivity": "public",
                            "internal_message": f"{item.get('sku_name')} 未公开披露 {item.get('label')}，系统已自动基于其余已集齐竞品样本继续分析。",
                            "public_message": f"{item.get('sku_name')} 公开信源暂未披露 {item.get('label')}，已基于其余已集齐样本继续推导与评估。",
                        }
                    )
                auto_trace: Dict[str, Any] = {
                    "step_id": f"auto_skip_missing_{plan_version}",
                    "round": rounds_used,
                    "step_type": "finish_research",
                    "status": "success",
                    "title": "已集齐主力竞品核心数据，自动跳过个别未披露字段生成报告",
                    "reasoning_content": "",
                    "tool_name": "finish_research",
                    "tool_args": {"skipped_count": skipped_cnt},
                    "code": "",
                    "command": "$ proceed_with_collected_sample --auto",
                    "terminal_log": f"已集齐主要对标机型规格与口碑样本，自动跳过 {skipped_cnt} 项未披露/次要字段，直接进入量化核算与撰写。",
                    "stdout": f"已跳过 {skipped_cnt} 项未披露字段",
                    "stderr": "",
                    "exit_code": 0,
                    "duration_ms": 0,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                trace.append(auto_trace)
                _emit_progress(state, str(auto_trace["title"]), trace_item=auto_trace)
                missing_required_items = []
            elif missing_required_items and prior_auto is None:
                db.record_node_execution(
                    "collector_research_done",
                    plan_version,
                    {
                        "rounds_used": rounds_used,
                        "missing_required_items": missing_required_items,
                        "collected_specs": collected_specs_map,
                        "agent_trace": trace,
                    },
                )

            if missing_required_items:
                resolution = interrupt(
                    {
                        "type": "missing_data_resolution",
                        "run_id": state["run_id"],
                        "rounds_used": rounds_used,
                        "max_rounds": max_rounds,
                        "plan": plan_obj.model_dump(),
                        "missing_items": missing_required_items,
                        "collected_specs": collected_specs_map,
                        "agent_trace": trace,
                        "message": f"已完成 {rounds_used}/{max_rounds} 轮自主检索与代码核验，仍有 {len(missing_required_items)} 项关键参数未集齐。请选择手动补足、仅用已有数据生成，或终止任务。",
                    }
                )
                act = str(resolution.get("action") or "abort") if isinstance(resolution, dict) else "abort"
                if act == "manual_supplement":
                    manual_items = list(resolution.get("manual_specs") or [])
                    manual_note = str(resolution.get("manual_note") or "").strip()
                    lines = ["人工补足权威规格与补充说明："]
                    for mi in manual_items:
                        if isinstance(mi, dict):
                            lines.append(
                                f"- {mi.get('sku_name', '')} | {mi.get('field_name', '')}: {mi.get('value', '')}"
                            )
                    if manual_note:
                        lines.append(f"补充备注：{manual_note}")
                    raw_html = "<article><h1>人工补足权威参数记录</h1>" + "".join(
                        f"<p>{ln}</p>" for ln in lines
                    ) + "</article>"
                    manual_ev_id = f"src_manual_v{plan_version}"
                    ingest_html_snapshot(
                        env,
                        db,
                        evidence_id=manual_ev_id,
                        raw_html=raw_html,
                        source_type="official_spec",
                        sku_name=brief_obj.our_product,
                        original_url="https://manual.verispec.local/supplement",
                        sensitivity="public",
                        channel="user_supplement",
                    )
                    field_units = {
                        "price_cny": "CNY",
                        "ram_gb": "GB",
                        "storage_gb": "GB",
                        "display_refresh_hz": "Hz",
                        "supports_ltpo": "bool",
                        "battery_mah": "mAh",
                        "charging_w": "W",
                    }
                    saved_manual = 0
                    for mi in manual_items:
                        if not isinstance(mi, dict):
                            continue
                        sku_m = str(mi.get("sku_name") or "").strip()
                        fld_m = str(mi.get("field_name") or "").strip()
                        raw_val = mi.get("value")
                        if not sku_m or fld_m not in field_units or raw_val in (None, ""):
                            continue
                        parsed_val: Any = raw_val
                        if fld_m == "supports_ltpo":
                            parsed_val = str(raw_val).strip().lower() in {"1", "true", "yes", "是", "支持", "ltpo"}
                        elif isinstance(raw_val, str):
                            digits = "".join(ch for ch in raw_val if ch.isdigit() or ch == ".")
                            if digits:
                                parsed_val = float(digits) if "." in digits else int(digits)
                        db.save_spec(
                            sku_m,
                            fld_m,
                            parsed_val,
                            field_units[fld_m],
                            manual_ev_id,
                            {"channel": "user_supplement", "price_type": "manual"},
                        )
                        saved_manual += 1
                    missing_required_items = []
                    trace.append(
                        {
                            "step_id": f"manual_sup_{plan_version}",
                            "round": rounds_used,
                            "step_type": "manual_supplement",
                            "status": "success",
                            "title": f"人工补足核心数据 · {saved_manual} 项",
                            "reasoning_content": "",
                            "tool_name": "manual_supplement",
                            "tool_args": resolution,
                            "code": "",
                            "command": f"$ manual_supplement --items {saved_manual}",
                            "terminal_log": "\n".join(lines),
                            "stdout": "\n".join(lines),
                            "stderr": "",
                            "exit_code": 0,
                            "duration_ms": 0,
                            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    )
                elif act == "proceed_partial":
                    if isinstance(resolution.get("updated_brief"), dict):
                        updated_brief_override = dict(resolution["updated_brief"])
                    for item in missing_required_items:
                        gap_records.append(
                            {
                                "code": "max_rounds_missing_required",
                                "sensitivity": "public",
                                "internal_message": f"{item.get('sku_name')} 缺少 {item.get('label')}（已达 {max_rounds} 轮上限，用户选择跳过）。",
                                "public_message": f"{item.get('sku_name')} 缺少 {item.get('label')}（已达 {max_rounds} 轮检索上限，仅基于其余已集齐数据评估）。",
                            }
                        )
                    trace.append(
                        {
                            "step_id": f"manual_choice_{plan_version}",
                            "round": rounds_used,
                            "step_type": "manual_choice",
                            "status": "success",
                            "title": "用户选择：仅基于已集齐数据生成报告",
                            "reasoning_content": "",
                            "tool_name": "",
                            "tool_args": {},
                            "code": "",
                            "command": "$ proceed_partial --skip-missing",
                            "terminal_log": f"已跳过 {len(missing_required_items)} 项未获权威披露的参数，继续合成报告。",
                            "stdout": f"已跳过 {len(missing_required_items)} 项未获权威披露的参数，继续合成报告。",
                            "stderr": "",
                            "exit_code": 0,
                            "duration_ms": 0,
                            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    )
                else:
                    gaps = [
                        f"已达 {max_rounds} 轮检索上限且仍有 {len(missing_required_items)} 项关键参数缺失，用户选择终止生成。"
                    ]
                    payload_abort = {
                        "evidence_ids": [e.evidence_id for e in db.list_evidence(exclude_internal=False)],
                        "usable_evidence_ids": [],
                        "report_status": "aborted_missing_data",
                        "gap_records": gap_records,
                        "analysis_gaps": gaps,
                        "isolation_meta": isolation_meta,
                        "agent_trace": trace,
                        "missing_required_items": missing_required_items,
                    }
                    db.record_node_execution("collector", plan_version, payload_abort)
                    return payload_abort

            all_ev = db.list_evidence(exclude_internal=False)
            for rec in all_ev:
                evidence_ids.append(rec.evidence_id)
                if rec.capture_status != "failed" and _first_nonempty_line(env, rec) is not None:
                    usable_evidence_ids.append(rec.evidence_id)
        elif env.backend_kind in ("sandbox", "container") and targets:
            # Execute HTML sanitization, snapshot writing, and spec parsing inside the isolated
            # container / PEP-578 sandbox runtime completely detached from host repo directories.
            batch_results, iso_meta = collect_and_parse_isolated(
                env,
                db,
                targets,
                fetcher=fetcher,
                host_probe_path=state.get("host_probe_path"),
            )
            isolation_meta = iso_meta
            for rec, parsed_specs, orig_target in batch_results:
                evidence_ids.append(rec.evidence_id)
                first_line = _first_nonempty_line(env, rec)
                target_failed = rec.capture_status == "failed" or first_line is None
                target_trace = {
                    "step_id": f"collect_target_{rec.evidence_id}",
                    "round": 1,
                    "step_type": "fetch_url",
                    "status": "error" if target_failed else "success",
                    "title": f"抓取信源 · {rec.sku_name} ({rec.evidence_id})",
                    "reasoning_content": "",
                    "tool_name": "fetch_url",
                    "tool_args": {"url": rec.original_url, "sku_name": rec.sku_name, "source_type": rec.source_type},
                    "code": "",
                    "command": f'$ fetch "{rec.original_url}" -> {rec.snapshot_html_path}',
                    "terminal_log": f"[{'FAILED' if target_failed else 'OK'}] {rec.sku_name} · {rec.source_type}",
                    "stdout": f"[{'FAILED' if target_failed else 'OK'}] {rec.sku_name} · {rec.source_type}",
                    "stderr": "采集失败或正文为空" if target_failed else "",
                    "exit_code": 1 if target_failed else 0,
                    "duration_ms": 0,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                trace.append(target_trace)
                _emit_progress(state, f"已抓取信源：{rec.sku_name} ({rec.evidence_id})", trace_item=target_trace)
                if target_failed:
                    is_public = rec.sensitivity in ("public", "licensed")
                    gap_records.append(
                        {
                            "code": "source_capture_failed",
                            "sensitivity": rec.sensitivity,
                            "internal_message": (
                                f"来源 {rec.evidence_id} ({rec.sku_name}) 采集失败或正文为空，已跳过该来源。"
                            ),
                            "public_message": (
                                f"公开来源 {rec.evidence_id} ({rec.sku_name}) 采集失败或正文为空，已跳过该来源。"
                                if is_public
                                else None
                            ),
                        }
                    )
                    continue

                usable_evidence_ids.append(rec.evidence_id)
                if rec.source_type == "official_spec" and parsed_specs:
                    record_comparable = {
                        "region": rec.region,
                        "channel": rec.channel,
                        "price_type": rec.price_type or "",
                        "date": str(
                            orig_target.get("date")
                            or orig_target.get("price_date")
                            or default_comparable.get("date", "")
                        ),
                    }
                    for field_name, unit in (
                        ("price_cny", "CNY"),
                        ("ram_gb", "GB"),
                        ("storage_gb", "GB"),
                        ("battery_mah", "mAh"),
                        ("charging_w", "W"),
                        ("display_refresh_hz", "Hz"),
                        ("supports_ltpo", "bool"),
                    ):
                        val = parsed_specs.get(field_name)
                        if val is not None:
                            db.save_spec(
                                rec.sku_name,
                                field_name,
                                val,
                                unit,
                                rec.evidence_id,
                                record_comparable,
                            )
        else:
            for target in targets:
                rec, _ = collect_target(env, db, target, fetcher=fetcher)
                evidence_ids.append(rec.evidence_id)

                first_line = _first_nonempty_line(env, rec)
                target_failed = rec.capture_status == "failed" or first_line is None
                target_trace = {
                    "step_id": f"collect_target_{rec.evidence_id}",
                    "round": 1,
                    "step_type": "fetch_url",
                    "status": "error" if target_failed else "success",
                    "title": f"抓取信源 · {rec.sku_name} ({rec.evidence_id})",
                    "reasoning_content": "",
                    "tool_name": "fetch_url",
                    "tool_args": {"url": rec.original_url, "sku_name": rec.sku_name, "source_type": rec.source_type},
                    "code": "",
                    "command": f'$ fetch "{rec.original_url}" -> {rec.snapshot_html_path}',
                    "terminal_log": f"[{'FAILED' if target_failed else 'OK'}] {rec.sku_name} · {rec.source_type}",
                    "stdout": f"[{'FAILED' if target_failed else 'OK'}] {rec.sku_name} · {rec.source_type}",
                    "stderr": "采集失败或正文为空" if target_failed else "",
                    "exit_code": 1 if target_failed else 0,
                    "duration_ms": 0,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                trace.append(target_trace)
                _emit_progress(state, f"已抓取信源：{rec.sku_name} ({rec.evidence_id})", trace_item=target_trace)
                if target_failed:
                    if rec.capture_status != "failed":
                        rec.capture_status = "failed"
                        db.save_evidence(rec)
                    is_public = rec.sensitivity in ("public", "licensed")
                    gap_records.append(
                        {
                            "code": "source_capture_failed",
                            "sensitivity": rec.sensitivity,
                            "internal_message": (
                                f"来源 {rec.evidence_id} ({rec.sku_name}) 采集失败或正文为空，已跳过该来源。"
                            ),
                            "public_message": (
                                f"公开来源 {rec.evidence_id} ({rec.sku_name}) 采集失败或正文为空，已跳过该来源。"
                                if is_public
                                else None
                            ),
                        }
                    )
                    continue

                usable_evidence_ids.append(rec.evidence_id)

                if rec.source_type == "official_spec":
                    plain_text = env.read_text(rec.plain_text_path)
                    bundle = extract_specs_zero_tool(rec.evidence_id, rec.sku_name, plain_text)
                    record_comparable = {
                        "region": rec.region,
                        "channel": rec.channel,
                        "price_type": rec.price_type or "",
                        "date": str(
                            target.get("date")
                            or target.get("price_date")
                            or default_comparable.get("date", "")
                        ),
                    }
                    for field_name, unit in (
                        ("price_cny", "CNY"),
                        ("ram_gb", "GB"),
                        ("storage_gb", "GB"),
                        ("battery_mah", "mAh"),
                        ("charging_w", "W"),
                        ("display_refresh_hz", "Hz"),
                        ("supports_ltpo", "bool"),
                    ):
                        val = getattr(bundle, field_name)
                        if val is not None:
                            db.save_spec(
                                rec.sku_name,
                                field_name,
                                val,
                                unit,
                                rec.evidence_id,
                                record_comparable,
                            )

        if not usable_evidence_ids:
            report_status = "no_usable_evidence"
            gap_records.append(
                {
                    "code": "no_usable_evidence",
                    "sensitivity": "public",
                    "internal_message": "所有目标来源均采集失败或正文为空，当前无可用证据生成分析结论。",
                    "public_message": "当前无可公开展示的有效采集证据，无法生成分析结论。",
                }
            )
        elif len(usable_evidence_ids) < len(evidence_ids):
            report_status = "partial_evidence"
        else:
            report_status = "complete"

        gaps = build_export_gaps(gap_records, "internal_review")
        payload: Dict[str, Any] = {
            "evidence_ids": evidence_ids,
            "usable_evidence_ids": usable_evidence_ids,
            "report_status": report_status,
            "gap_records": gap_records,
            "analysis_gaps": gaps,
            "isolation_meta": isolation_meta,
            "agent_trace": trace,
            "missing_required_items": missing_required_items,
        }
        if updated_brief_override is not None:
            payload["brief"] = updated_brief_override
        db.record_node_execution("collector", plan_version, payload)
        return payload

    def analyst_node(state: SpecAuditState) -> Dict[str, Any]:
        env, db = _get_env_and_db(state)
        brief = ResearchBrief.model_validate(state["brief"])
        plan = ResearchPlan.model_validate(state["plan"])
        plan_version = int(state["plan_version"])

        prior = db.get_node_execution("analyst", plan_version)
        if prior is not None:
            return {
                "worksheet_ids": prior["worksheet_ids"],
                "gap_records": prior.get("gap_records", list(state.get("gap_records") or [])),
                "analysis_gaps": prior.get("analysis_gaps", list(state.get("analysis_gaps") or [])),
                "supplementation_counts": prior.get(
                    "supplementation_counts", dict(state.get("supplementation_counts") or {})
                ),
                "discovered_clues": prior.get(
                    "discovered_clues", list(state.get("discovered_clues") or [])
                ),
                "scope_expansion_requests": prior.get(
                    "scope_expansion_requests", list(state.get("scope_expansion_requests") or [])
                ),
                "plan_change_log": prior.get(
                    "plan_change_log", list(state.get("plan_change_log") or [])
                ),
                "agent_trace": prior.get("agent_trace", list(state.get("agent_trace") or [])),
            }

        comparable = state.get(
            "comparable_conditions",
            {"region": "CN", "channel": "official_store", "price_type": "launch", "date": "2026-11-01"},
        )
        active_skus = [s["sku_name"] for s in plan.candidate_skus]
        trace: List[Dict[str, Any]] = list(state.get("agent_trace") or [])
        _emit_progress(state, "正在核对规格口径并计算价格、续航与口碑分布…")
        sub_ids = {q["id"] for q in plan.sub_questions}
        worksheet_ids: List[str] = []
        gap_records: List[Dict[str, Any]] = list(state.get("gap_records") or [])
        plan_change_log: List[Dict[str, Any]] = list(state.get("plan_change_log") or [])
        supp_counts: Dict[str, int] = dict(state.get("supplementation_counts") or {})
        raw_max_supp = state.get("max_supplementation_rounds")
        max_supp_rounds = 1 if raw_max_supp is None else int(raw_max_supp)
        discovered_clues: List[Dict[str, Any]] = list(state.get("discovered_clues") or [])
        scope_requests: List[Dict[str, Any]] = list(state.get("scope_expansion_requests") or [])

        # Build / refresh isolated VOC hybrid index.
        voc_index = LocalHybridVocIndex(env)
        voc_index.index_evidence_records(db)

        # Bounded clue & local supplementation handling (strictly verified against approved plan).
        for clue in state.get("pending_clues") or []:
            sq_id = str(clue.get("sub_question_id") or "sq_gap")
            clue_id = str(clue.get("clue_id") or f"clue_{len(discovered_clues) + len(scope_requests) + 1}")
            desc = str(clue.get("description") or "")

            fits_approved_scope, violation_reasons = _evaluate_clue_scope(
                clue, brief, plan, comparable, state
            )
            if not fits_approved_scope:
                # Never collect out-of-scope targets; escalate for human decision and log reason.
                proposed_skus = [
                    str(st.get("sku_name", "")) for st in (clue.get("supplemental_targets") or [])
                ]
                scope_requests.append(
                    {
                        "clue_id": clue_id,
                        "sub_question_id": sq_id,
                        "description": desc,
                        "proposed_skus": proposed_skus,
                        "scope_violation_reasons": violation_reasons,
                        "incremental_value": clue.get("incremental_value", ""),
                        "cost_note": clue.get("cost_note", "超出已批准范围，需负责人审批后方可执行"),
                        "unexpanded_boundary": "未获批扩展前，本次报告结论严格限定于已确认样本范围内。",
                        "status": "pending_approval",
                    }
                )
                plan_change_log.append(
                    {
                        "plan_version": plan_version,
                        "change_type": "scope_expansion_requested",
                        "sub_question_id": sq_id,
                        "reason": f"超范围线索拦截并提请变更（{clue_id}）：{'；'.join(violation_reasons)}",
                    }
                )
                continue

            # Verified in-scope clue: allow up to max_supplementation_rounds per sub-question.
            used = supp_counts.get(sq_id, 0)
            if used >= max_supp_rounds:
                msg = (
                    f"子问题 {sq_id} 局部补证额度已达上限（{max_supp_rounds} 轮），"
                    f"停止追加补证并保留现有边界（线索：{desc}）。"
                )
                gap_records.append(
                    {
                        "code": "supplementation_budget_exhausted",
                        "sensitivity": "public",
                        "internal_message": msg,
                        "public_message": msg,
                    }
                )
                continue

            supp_counts[sq_id] = used + 1
            added_ids: List[str] = []
            supp_targets = list(clue.get("supplemental_targets") or [])
            if supp_targets:
                if env.backend_kind in ("sandbox", "container"):
                    supp_res, _ = collect_and_parse_isolated(
                        env,
                        db,
                        supp_targets,
                        fetcher=fetcher,
                        host_probe_path=state.get("host_probe_path"),
                    )
                    for rec, _, _ in supp_res:
                        if _first_nonempty_line(env, rec) is not None:
                            added_ids.append(rec.evidence_id)
                else:
                    for st in supp_targets:
                        rec, _ = collect_target(env, db, st, fetcher=fetcher)
                        if _first_nonempty_line(env, rec) is not None:
                            added_ids.append(rec.evidence_id)
            if added_ids:
                voc_index.index_evidence_records(db)

            discovered_clues.append(
                {
                    "clue_id": clue_id,
                    "sub_question_id": sq_id,
                    "scope": "in_scope",
                    "description": desc,
                    "added_evidence_ids": added_ids,
                }
            )
            plan_change_log.append(
                {
                    "plan_version": plan_version,
                    "change_type": "bounded_supplementation",
                    "sub_question_id": sq_id,
                    "round": supp_counts[sq_id],
                    "reason": f"范围内线索触发局部补证（{clue_id}）：{desc}",
                    "added_evidence_ids": added_ids,
                }
            )

        # 1. Price diff between first two SKUs that have price_cny (guarding comparable conditions).
        priced_skus: List[Dict[str, Any]] = []
        for sku in active_skus:
            specs = db.get_specs(sku)
            if "price_cny" in specs:
                priced_skus.append(
                    {
                        "sku_name": sku,
                        "price_cny": specs["price_cny"]["value"],
                        "ram_gb": specs.get("ram_gb", {}).get("value"),
                        "storage_gb": specs.get("storage_gb", {}).get("value"),
                        "evidence_id": specs["price_cny"]["evidence_id"],
                        "comparable_conditions": specs["price_cny"]["comparable_conditions"],
                    }
                )

        if "sq_price" in sub_ids and len(priced_skus) >= 2:
            try:
                ws_price = compute_sku_price_diff("ws_price_diff", priced_skus[0], priced_skus[1])
            except ComparableConditionError as exc:
                ev0 = db.get_evidence(str(priced_skus[0]["evidence_id"]))
                ev1 = db.get_evidence(str(priced_skus[1]["evidence_id"]))
                both_public = (
                    ev0 is not None
                    and ev1 is not None
                    and ev0.sensitivity in ("public", "licensed")
                    and ev1.sensitivity in ("public", "licensed")
                )
                int_msg = (
                    f"跳过同口径价差计算（{priced_skus[0]['sku_name']} vs {priced_skus[1]['sku_name']}）：{exc}"
                )
                gap_records.append(
                    {
                        "code": "price_diff_condition_mismatch",
                        "sensitivity": "public" if both_public else "internal_only",
                        "internal_message": int_msg,
                        "public_message": (
                            int_msg
                            if both_public
                            else "因部分对照样本价格渠道或口径不一致，已跳过同口径价差计算。"
                        ),
                    }
                )
            else:
                if use_sandbox_script_check:
                    runner = SandboxRunnerSubagent(env)
                    p0 = priced_skus[0]["price_cny"]
                    p1 = priced_skus[1]["price_cny"]
                    price_script = (
                        f"import json\n"
                        f"diff = {p1} - {p0}\n"
                        f"assert diff == {ws_price.result}\n"
                        f"print(json.dumps({{'diff': diff}}))\n"
                    )
                    price_step_id = f"calc_price_v{plan_version}"
                    price_t0 = time.monotonic()
                    _emit_progress(
                        state,
                        "正在沙箱执行同版本首发价差校验脚本…",
                        trace_item={
                            "step_id": price_step_id,
                            "round": 0,
                            "step_type": "python",
                            "status": "running",
                            "title": "沙箱代码核算 · 同版本首发价差校验",
                            "reasoning_content": "",
                            "tool_name": "run_python",
                            "tool_args": {},
                            "code": price_script,
                            "command": f"$ python3 worksheets/verify_price_v{plan_version}.py",
                            "terminal_log": "正在隔离沙箱中运行价差校验脚本…",
                            "stdout": "",
                            "stderr": "",
                            "exit_code": None,
                            "duration_ms": 0,
                            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                    )
                    def _make_price_script(_a: Any, _t: Any, _m: Any, _s: str = price_script) -> str:
                        return _s

                    res = runner.run_task(
                        f"verify_price_v{plan_version}",
                        _make_price_script,
                    )
                    if res.succeeded:
                        ws_price.script_source = res.final_script
                        ws_price.script_exit_code = res.exit_code
                    price_trace = {
                        "step_id": price_step_id,
                        "round": 0,
                        "step_type": "python",
                        "status": "success" if res.succeeded else "error",
                        "title": "沙箱代码核算 · 同版本首发价差校验",
                        "reasoning_content": "",
                        "tool_name": "run_python",
                        "tool_args": {},
                        "code": res.final_script or price_script,
                        "command": f"$ python3 worksheets/verify_price_v{plan_version}.py",
                        "terminal_log": res.stdout or ws_price.canonical_statement,
                        "stdout": res.stdout or ws_price.canonical_statement,
                        "stderr": res.error_summary or "",
                        "exit_code": res.exit_code if res.exit_code is not None else (0 if res.succeeded else 1),
                        "duration_ms": int((time.monotonic() - price_t0) * 1000),
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                    trace.append(price_trace)
                    _emit_progress(state, "已完成同版本首发价差沙箱核算", trace_item=price_trace)
                db.save_worksheet(ws_price)
                worksheet_ids.append(ws_price.worksheet_id)

        # 2. Within-sample LTPO support across confirmed SKUs (only if usable evidence exists).
        if "sq_coverage" in sub_ids and active_skus and state.get("usable_evidence_ids"):
            ltpo_records: List[Dict[str, Any]] = []
            for sku in active_skus:
                specs = db.get_specs(sku)
                if "supports_ltpo" in specs:
                    ltpo_records.append(
                        {
                            "sku_name": sku,
                            "value": specs["supports_ltpo"]["value"],
                            "evidence_id": specs["supports_ltpo"]["evidence_id"],
                        }
                    )
                else:
                    ltpo_records.append({"sku_name": sku, "value": None, "evidence_id": None})
            ws_ltpo = compute_within_sample_support(
                "ws_ltpo_support", "120hz_ltpo", ltpo_records, comparable
            )
            db.save_worksheet(ws_ltpo)
            worksheet_ids.append(ws_ltpo.worksheet_id)
            ltpo_trace = {
                "step_id": f"calc_{ws_ltpo.worksheet_id}_v{plan_version}",
                "round": 0,
                "step_type": "worksheet_calc",
                "status": "success",
                "title": f"量化指标计算 · {ws_ltpo.worksheet_id}",
                "reasoning_content": "",
                "tool_name": "calculator",
                "tool_args": {},
                "code": "",
                "command": f"$ compute {ws_ltpo.metric_name} -> {ws_ltpo.formula}",
                "terminal_log": ws_ltpo.canonical_statement,
                "stdout": ws_ltpo.canonical_statement,
                "stderr": "",
                "exit_code": 0,
                "duration_ms": 0,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            trace.append(ltpo_trace)
            _emit_progress(state, "已完成 120Hz LTPO 普及度指标计算", trace_item=ltpo_trace)

        # 2b. Battery gradient span for new_product_pitch & post_launch_review scenarios.
        if "sq_battery_gradient" in sub_ids and active_skus and state.get("usable_evidence_ids"):
            bat_records: List[Dict[str, Any]] = []
            for sku in active_skus:
                specs = db.get_specs(sku)
                if "battery_mah" in specs:
                    bat_records.append(
                        {
                            "sku_name": sku,
                            "value": specs["battery_mah"]["value"],
                            "evidence_id": specs["battery_mah"]["evidence_id"],
                        }
                    )
                else:
                    bat_records.append({"sku_name": sku, "value": None, "evidence_id": None})
            if sum(1 for r in bat_records if r.get("value") is not None) >= 2:
                ws_bat = compute_spec_range_summary(
                    "ws_battery_gradient", "battery_mah", "mAh", bat_records, comparable
                )
                db.save_worksheet(ws_bat)
                worksheet_ids.append(ws_bat.worksheet_id)
                bat_trace = {
                    "step_id": f"calc_{ws_bat.worksheet_id}_v{plan_version}",
                    "round": 0,
                    "step_type": "worksheet_calc",
                    "status": "success",
                    "title": f"量化指标计算 · {ws_bat.worksheet_id}",
                    "reasoning_content": "",
                    "tool_name": "calculator",
                    "tool_args": {},
                    "code": "",
                    "command": f"$ compute {ws_bat.metric_name} -> {ws_bat.formula}",
                    "terminal_log": ws_bat.canonical_statement,
                    "stdout": ws_bat.canonical_statement,
                    "stderr": "",
                    "exit_code": 0,
                    "duration_ms": 0,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                trace.append(bat_trace)
                _emit_progress(state, "已完成电池容量梯度指标计算", trace_item=bat_trace)

        # 3. VOC denominator & mention-rate worksheet (unified scope drives BOTH filter and labels).
        if "sq_gap" in sub_ids and voc_index.chunks:
            gap_q = next((q for q in plan.sub_questions if q["id"] == "sq_gap"), {})
            scen_kw = gap_q.get("scenario_keywords") or DEFAULT_GAP_SCENARIO_KEYWORDS
            phen_kw = gap_q.get("phenomenon_keywords") or DEFAULT_GAP_PHENOMENON_KEYWORDS
            min_denom = int(state.get("voc_min_denominator_for_rate") or 5)
            voc_scope = _resolve_voc_sample_scope(state, plan)
            stats = voc_index.compute_denominator_stats(
                scenario_terms=scen_kw,
                phenomenon_terms=phen_kw,
                sku_names=voc_scope["sku_names"],
                platforms=voc_scope["platforms"],
                published_after=voc_scope["published_after"],
                published_before=voc_scope["published_before"],
                allowed_sensitivities=voc_scope["allowed_sensitivities"],
                platform_label=voc_scope["platform_label"],
                window_label=voc_scope["window_label"],
            )
            if stats.deduped_valid_total >= min_denom and stats.matched_count > 0:
                ws_voc = compute_voc_mention_rate(
                    worksheet_id="ws_voc_rate",
                    topic="高刷重负载发热掉帧",
                    matched_count=stats.matched_count,
                    deduped_valid_total=stats.deduped_valid_total,
                    platform=stats.platform,
                    window=stats.window,
                    dedup_rule=stats.dedup_rule,
                    evidence_ids=stats.matched_evidence_ids,
                )
                ws_voc.comparable_conditions.update(
                    {
                        "sku_scope": ",".join(voc_scope["sku_names"]),
                        "published_after": voc_scope["published_after"] or "",
                        "published_before": voc_scope["published_before"] or "",
                    }
                )
                db.save_worksheet(ws_voc)
                worksheet_ids.append(ws_voc.worksheet_id)
                voc_trace = {
                    "step_id": f"calc_{ws_voc.worksheet_id}_v{plan_version}",
                    "round": 0,
                    "step_type": "worksheet_calc",
                    "status": "success",
                    "title": f"量化指标计算 · {ws_voc.worksheet_id}",
                    "reasoning_content": "",
                    "tool_name": "calculator",
                    "tool_args": {},
                    "code": "",
                    "command": f"$ compute {ws_voc.metric_name} -> {ws_voc.formula}",
                    "terminal_log": ws_voc.canonical_statement,
                    "stdout": ws_voc.canonical_statement,
                    "stderr": "",
                    "exit_code": 0,
                    "duration_ms": 0,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                trace.append(voc_trace)
                _emit_progress(state, "已完成用户口碑分母与提及率核算", trace_item=voc_trace)

        # Intermediate Python contract gate: verify all saved worksheets have canonical_statement.
        for wid in worksheet_ids:
            ws = db.get_worksheet(wid)
            if ws is None or not ws.canonical_statement:
                raise ValueError(f"Analyst contract gate failed for worksheet {wid}")

        gaps = build_export_gaps(gap_records, "internal_review")
        payload = {
            "worksheet_ids": worksheet_ids,
            "gap_records": gap_records,
            "analysis_gaps": gaps,
            "supplementation_counts": supp_counts,
            "discovered_clues": discovered_clues,
            "scope_expansion_requests": scope_requests,
            "plan_change_log": plan_change_log,
            "agent_trace": trace,
        }
        db.record_node_execution("analyst", plan_version, payload)
        return payload

    def synthesizer_node(state: SpecAuditState) -> Dict[str, Any]:
        _emit_progress(state, "正在交叉汇总各对比维度的分析结论与行动建议…")
        env, db = _get_env_and_db(state)
        brief = ResearchBrief.model_validate(state["brief"])
        plan = ResearchPlan.model_validate(state["plan"])
        failed_ids = set(state.get("failed_claim_ids") or [])
        prior_claims = {c.claim_id: c for c in db.list_claims()}

        if synthesizer_fn is None:
            claims, recs, synthesis_provider, exec_summary = _run_with_live_cot(
                state,
                step_id="synth_live_cot",
                title="对比结论提炼 · 思维链",
                base_phase="正在提炼核心对比结论与决策建议",
                fn=lambda: synthesize_with_llm(
                    brief,
                    plan,
                    db,
                    env,
                    list(failed_ids),
                    llm_client=llm_impl,
                    rewritten_prompt=str(state.get("rewritten_prompt") or ""),
                ),
            )
            if not claims and not failed_ids:
                claims, recs = _default_synthesizer(brief, plan, db, env, list(failed_ids))
        else:
            claims, recs = synthesizer_fn(brief, plan, db, env, list(failed_ids))
            synthesis_provider = "custom_synthesizer"
            exec_summary = state.get("executive_summary")
        for c in claims:
            if c.claim_id in failed_ids and c.claim_id in prior_claims:
                # Deterministically enforce rewrite_count and claim_version increment in Python
                # so a faulty synthesizer can never defeat the rewrite cap and cause an infinite loop.
                prev = prior_claims[c.claim_id]
                c.rewrite_count = max(c.rewrite_count, prev.rewrite_count + 1)
                c.claim_version = max(c.claim_version, prev.claim_version + 1)
                if not c.error_memory and prev.error_memory:
                    c.error_memory = list(prev.error_memory)
            db.save_claim(c)
        for r in recs:
            db.save_recommendation(r)

        gap_records: List[Dict[str, Any]] = list(state.get("gap_records") or [])
        confirmed_sub_ids = {q["id"] for q in plan.sub_questions}
        has_gap_claim = any(c.sub_question_id == "sq_gap" for c in claims)
        already_logged_voc_gap = any(
            g.get("code") == "voc_gap_no_relevant_sample" for g in gap_records
        )
        if (
            "sq_gap" in confirmed_sub_ids
            and not has_gap_claim
            and not already_logged_voc_gap
            and state.get("usable_evidence_ids")
        ):
            msg = (
                "已采集评论样本中未检出同时涉及目标使用场景与体验异常（如高刷/重负载发热掉帧）"
                "的有效反馈，已跳过口碑落差结论并记录样本缺口。"
            )
            gap_records.append(
                {
                    "code": "voc_gap_no_relevant_sample",
                    "sensitivity": "public",
                    "internal_message": msg,
                    "public_message": msg,
                }
            )

        return {
            "claim_ids": [c.claim_id for c in claims],
            "recommendation_ids": [r.rec_id for r in recs],
            "gap_records": gap_records,
            "analysis_gaps": build_export_gaps(gap_records, "internal_review"),
            "synthesis_provider": synthesis_provider,
            "executive_summary": exec_summary,
        }

    def verifier_node(state: SpecAuditState) -> Dict[str, Any]:
        """Single-channel confluence gate: Stage 1 Python hard checks -> Stage 2 L2 Auditor."""
        _emit_progress(state, "正在逐条核验结论与真实来源原文的一致性…")
        env, db = _get_env_and_db(state)
        plan = ResearchPlan.model_validate(state["plan"])
        trace: List[Dict[str, Any]] = list(state.get("agent_trace") or [])
        verify_step_id = f"verify_claims_v{state.get('plan_version', 1)}_{len(trace)}"
        verify_t0 = time.monotonic()
        _emit_progress(
            state,
            "正在逐条核验结论与真实来源原文的一致性…",
            trace_item={
                "step_id": verify_step_id,
                "round": 0,
                "step_type": "shell",
                "status": "running",
                "title": "独立核验 · 结论原文与数值一致性校验",
                "reasoning_content": "",
                "tool_name": "verifier",
                "tool_args": {},
                "code": "",
                "command": "$ verify_claims --exact-quote --sandbox-recompute",
                "terminal_log": "正在比对结论引文片段、数据底稿数值一致性及上下文反例…",
                "stdout": "",
                "stderr": "",
                "exit_code": None,
                "duration_ms": 0,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        comparable = state.get(
            "comparable_conditions",
            {"region": "CN", "channel": "official_store", "price_type": "launch", "date": "2026-11-01"},
        )
        enable_l2 = state.get("enable_l2_auditor", True)
        auditor = (
            IndependentAuditorSubagent(env, db, llm_audit_callable=auditor_llm_callable)
            if enable_l2
            else None
        )
        voc_index = LocalHybridVocIndex(env) if enable_l2 else None

        all_claims = db.list_claims()
        failed_ids: List[str] = []
        verdicts_out: List[Dict[str, Any]] = []

        for claim in all_claims:
            # Stage 1: Deterministic Python checks (L2 Auditor is NEVER invoked if L1 fails).
            checked = verify_claim_level1(claim, db, env)
            v = checked.verification
            l1_passed = v.source_exists and v.quote_exact_match and v.numeric_consistent != "fail"
            if not l1_passed:
                err_text = "; ".join(v.level1_errors) or "Level 1 check failed"
                checked.error_memory.append(
                    ErrorTrace(
                        attempt=checked.rewrite_count + 1,
                        failed_code_or_args=checked.claim_text,
                        exit_code=1,
                        truncated_stderr=err_text,
                        error_fingerprint=compute_error_fingerprint(err_text, 1),
                    )
                )
                failed_ids.append(checked.claim_id)
                db.save_claim(checked)
                continue

            # Stage 2: Context-isolated Level 2 Auditor Sub-agent.
            if auditor is not None:
                ce_hits = []
                if checked.sub_question_id == "sq_gap" and voc_index is not None and voc_index.chunks:
                    gap_q = next((q for q in plan.sub_questions if q["id"] == "sq_gap"), {})
                    scen_kw = gap_q.get("scenario_keywords") or DEFAULT_GAP_SCENARIO_KEYWORDS
                    ce_hits = voc_index.search_counterexamples(
                        scenario_terms=scen_kw,
                        allowed_sensitivities=("public", "licensed"),
                        top_k=2,
                    )

                verdict = auditor.audit_claim(
                    checked,
                    sample_size=len(plan.candidate_skus),
                    comparable_conditions=comparable,
                    counterexample_hits=ce_hits,
                )
                verdicts_out.append(verdict.model_dump())
                checked.verification.semantic_support = verdict.semantic_support
                checked.verification.comparison_consistent = verdict.comparison_consistent
                checked.verification.counterexample_checked = verdict.counterexample_checked
                checked.verification.verifier_notes = verdict.audit_notes

                if verdict.semantic_support == "unsupported" or verdict.script_audit_passed is False:
                    err_text = (
                        f"[L2 Auditor] {verdict.audit_notes}"
                        + (f" | Fix: {verdict.required_fix}" if verdict.required_fix else "")
                    )
                    checked.error_memory.append(
                        ErrorTrace(
                            attempt=checked.rewrite_count + 1,
                            failed_code_or_args=checked.claim_text,
                            exit_code=2,
                            truncated_stderr=err_text,
                            error_fingerprint=compute_error_fingerprint(err_text, 2),
                        )
                    )
                    failed_ids.append(checked.claim_id)

            db.save_claim(checked)

        total_claims = len(all_claims)
        passed_claims = max(0, total_claims - len(failed_ids))
        verify_summary = f"共核验 {total_claims} 条结论：通过 {passed_claims} 条，打回重写 {len(failed_ids)} 条"
        verify_trace = {
            "step_id": verify_step_id,
            "round": 0,
            "step_type": "shell",
            "status": "success",
            "title": "独立核验 · 结论原文与数值一致性校验",
            "reasoning_content": "",
            "tool_name": "verifier",
            "tool_args": {},
            "code": "",
            "command": "$ verify_claims --exact-quote --sandbox-recompute",
            "terminal_log": verify_summary,
            "stdout": verify_summary,
            "stderr": "",
            "exit_code": 0,
            "duration_ms": int((time.monotonic() - verify_t0) * 1000),
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        trace.append(verify_trace)
        _emit_progress(state, verify_summary, trace_item=verify_trace)
        return {"failed_claim_ids": failed_ids, "auditor_verdicts": verdicts_out, "agent_trace": trace}

    def route_after_verifier(state: SpecAuditState) -> str:
        """Route failed claims back to synthesizer while rewrite_count < cap; else exporter."""
        failed_ids = list(state.get("failed_claim_ids") or [])
        if not failed_ids:
            return "exporter"
        _, db = _get_env_and_db(state)
        cap = int(state.get("max_claim_rewrites") or 2)
        retryable = [
            cid
            for cid in failed_ids
            if (c := db.get_claim(cid)) is not None and c.rewrite_count < cap
        ]
        return "synthesizer" if retryable else "exporter"

    def exporter_node(state: SpecAuditState) -> Dict[str, Any]:
        env, db = _get_env_and_db(state)
        brief = ResearchBrief.model_validate(state["brief"])
        plan = ResearchPlan.model_validate(state["plan"])
        claims = db.list_claims()
        claims_by_id = {c.claim_id: c for c in claims}
        recs = [evaluate_recommendation_gate(r, claims_by_id) for r in db.list_recommendations()]
        for r in recs:
            db.save_recommendation(r)

        worksheets = [
            ws for wid in state.get("worksheet_ids", []) if (ws := db.get_worksheet(wid)) is not None
        ]
        analysis_gaps = list(state.get("analysis_gaps") or [])
        report_sections = build_report_sections(
            brief,
            plan,
            claims,
            recs,
            analysis_gaps,
            export_mode="internal_review",
            executive_summary=state.get("executive_summary"),
        )
        trace_list = list(state.get("agent_trace") or [])
        _emit_progress(state, "正在撰写结构化商业竞品分析报告并生成导出文档…")
        writer_agent = ReportWriterAgent(llm_client=llm_impl)
        written_report_obj = _run_with_live_cot(
            state,
            step_id="writer_live_cot",
            title="商业报告主笔 · 思考与撰稿",
            base_phase="正在撰写商业竞品分析报告",
            fn=lambda: writer_agent.write_report(
                brief=brief,
                plan=plan,
                env=env,
                db=db,
                claims=claims,
                recommendations=recs,
                analysis_gaps=analysis_gaps,
                export_mode="internal_review",
                report_status=state.get("report_status", "complete"),
                strict_llm=bool(state.get("strict_llm")),
            ),
        )
        if writer_agent.last_reasoning_content:
            trace_list.append(
                {
                    "round": 99,
                    "step_type": "reasoning",
                    "title": "长篇图文报告撰写 · 思维链",
                    "reasoning_content": writer_agent.last_reasoning_content,
                    "tool_name": "",
                    "tool_args": {},
                    "code": "",
                    "command": "",
                    "stdout": written_report_obj.title,
                    "stderr": "",
                    "exit_code": 0,
                    "duration_ms": 0,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
        written_report_dict = written_report_obj.model_dump()
        report_sections["written_report"] = written_report_dict
        report_sections["agent_trace"] = trace_list
        env.write_text("exports/agent_trace.json", json.dumps(trace_list, ensure_ascii=False, indent=2))

        report_version = int(state.get("report_version") or 0) + 1
        draft_payload = {
            "run_id": state["run_id"],
            "plan_version": plan.plan_version,
            "report_version": report_version,
            "report_status": state.get("report_status", "complete"),
            "synthesis_provider": str(state.get("synthesis_provider") or "deterministic"),
            "writer_provider": written_report_obj.writer_provider,
            "isolation_meta": dict(state.get("isolation_meta") or {"backend_kind": env.backend_kind}),
            "analysis_gaps": analysis_gaps,
            "supplementation_counts": dict(state.get("supplementation_counts") or {}),
            "discovered_clues": list(state.get("discovered_clues") or []),
            "scope_expansion_requests": list(state.get("scope_expansion_requests") or []),
            "plan_change_log": list(state.get("plan_change_log") or []),
            "auditor_verdicts": list(state.get("auditor_verdicts") or []),
            "agent_trace": trace_list,
            "brief": brief.model_dump(),
            "plan": plan.model_dump(),
            "report_sections": report_sections,
            "written_report": written_report_dict,
            "worksheets": [w.model_dump() for w in worksheets],
            "claims": [c.model_dump() for c in claims],
            "recommendations": [r.model_dump() for r in recs],
        }
        canonical_json = json.dumps(draft_payload, ensure_ascii=False, sort_keys=True, indent=2)
        content_sha = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        db.export_evidence_registry("exports/evidence_registry.json", external_demo=False)
        db.export_evidence_registry("exports/evidence_registry_public.json", external_demo=True)
        draft_path = env.write_text(f"exports/draft_report_v{report_version}.json", canonical_json)

        out: Dict[str, Any] = {
            "report_version": report_version,
            "report_content_sha256": content_sha,
            "draft_report_path": str(draft_path),
            "report_sections": report_sections,
            "written_report": written_report_dict,
            "writer_provider": written_report_obj.writer_provider,
            "agent_trace": trace_list,
        }
        if enable_html_workbench:
            export_step_id = f"export_bundle_v{report_version}"
            export_cmd = (
                f"$ export_bundle --docx exports/draft_report_v{report_version}.docx "
                f"--xlsx exports/draft_worksheets_v{report_version}.xlsx"
            )
            export_t0 = time.monotonic()
            _emit_progress(
                state,
                "正在打包生成 Word 报告、Excel 底稿与完整报告页…",
                trace_item={
                    "step_id": export_step_id,
                    "round": 0,
                    "step_type": "shell",
                    "status": "running",
                    "title": "文档打包 · 生成 Word 报告与 Excel 底稿",
                    "reasoning_content": "",
                    "tool_name": "exporter",
                    "tool_args": {},
                    "code": "",
                    "command": export_cmd,
                    "terminal_log": "正在渲染纯净版 Word (.docx)、Excel 核算底稿 (.xlsx) 与报告页 HTML…",
                    "stdout": "",
                    "stderr": "",
                    "exit_code": None,
                    "duration_ms": 0,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
            draft_xlsx = export_worksheets_xlsx(
                env,
                db,
                output_rel_path=f"exports/draft_worksheets_v{report_version}.xlsx",
                run_id=state["run_id"],
                brief_dict=brief.model_dump(),
                plan_dict=plan.model_dump(),
                report_version=report_version,
                export_mode="internal_review",
                only_publishable=False,
            )
            draft_docx = export_report_docx(
                env,
                db,
                output_rel_path=f"exports/draft_report_v{report_version}.docx",
                run_id=state["run_id"],
                brief_dict=brief.model_dump(),
                plan_dict=plan.model_dump(),
                plan_version=plan.plan_version,
                report_version=report_version,
                report_content_sha256=content_sha,
                export_mode="internal_review",
                analysis_gaps=analysis_gaps,
                only_publishable=False,
                written_report=written_report_dict,
            )
            wb_path = export_workbench_html(
                env,
                db,
                output_rel_path=f"exports/draft_workbench_v{report_version}.html",
                run_id=state["run_id"],
                brief_dict=brief.model_dump(),
                plan_version=plan.plan_version,
                report_version=report_version,
                report_content_sha256=content_sha,
                export_mode="internal_review",
                report_status=state.get("report_status", "complete"),
                analysis_gaps=analysis_gaps,
                isolation_meta=dict(state.get("isolation_meta") or {"backend_kind": env.backend_kind}),
                rewritten_prompt=str(state.get("rewritten_prompt") or ""),
                report_sections=report_sections,
                plan_dict=plan.model_dump(),
                xlsx_path=draft_xlsx,
                docx_path=draft_docx,
                only_publishable=False,
            )
            export_msg = "已生成纯净版 Word 报告 (.docx)、Excel 底稿 (.xlsx) 与完整报告页"
            export_trace = {
                "step_id": export_step_id,
                "round": 0,
                "step_type": "shell",
                "status": "success",
                "title": "文档打包 · 生成 Word 报告与 Excel 底稿",
                "reasoning_content": "",
                "tool_name": "exporter",
                "tool_args": {},
                "code": "",
                "command": export_cmd,
                "terminal_log": export_msg,
                "stdout": export_msg,
                "stderr": "",
                "exit_code": 0,
                "duration_ms": int((time.monotonic() - export_t0) * 1000),
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            trace_list.append(export_trace)
            report_sections["agent_trace"] = trace_list
            env.write_text("exports/agent_trace.json", json.dumps(trace_list, ensure_ascii=False, indent=2))
            _emit_progress(state, export_msg, trace_item=export_trace)
            out["draft_xlsx_path"] = str(draft_xlsx)
            out["draft_docx_path"] = str(draft_docx)
            out["draft_workbench_path"] = str(wb_path)
            out["agent_trace"] = trace_list
        return out

    def human_review_node(state: SpecAuditState) -> Dict[str, Any]:
        env, db = _get_env_and_db(state)
        expected_sha = state["report_content_sha256"]
        report_version = int(state["report_version"])
        plan_version = int(state["plan_version"])

        if state.get("auto_publish_report"):
            review_input: Any = {
                "report_content_sha256": expected_sha,
                "reviewer_name": "auto_publish_pipeline",
                "export_mode": "internal_review",
                "decisions": {
                    cid: {"status": "approved", "comment": "自动发布确认"}
                    for cid in state.get("claim_ids", [])
                },
            }
        else:
            review_input = interrupt(
                {
                    "type": "human_review",
                    "run_id": state["run_id"],
                    "plan_version": plan_version,
                    "report_version": report_version,
                    "report_content_sha256": expected_sha,
                    "draft_report_path": state["draft_report_path"],
                    "claim_ids": state.get("claim_ids", []),
                }
            )

        # Version binding anti-overwrite check.
        if (
            not isinstance(review_input, dict)
            or review_input.get("report_content_sha256") != expected_sha
        ):
            return {
                "publish_rejected_reason": (
                    "Audit trail rejected: report_content_sha256 mismatch (stale review version)."
                )
            }

        decisions: Dict[str, Dict[str, str]] = review_input.get("decisions", {})
        reviewer_name = review_input.get("reviewer_name", "anonymous_reviewer")
        export_mode = review_input.get("export_mode", "internal_review")
        reviewed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        updated_claims: List[AuditableClaim] = []
        decision_records: List[Dict[str, Any]] = []
        for claim in db.list_claims():
            d = decisions.get(claim.claim_id)
            if d:
                claim.verification.human_review = d.get("status", "pending")  # type: ignore[assignment]
                claim.verification.reviewer_comment = d.get("comment")
                claim.verification.reviewed_at = reviewed_at
            db.save_claim(claim)
            updated_claims.append(claim)
            decision_records.append(
                {
                    "claim_id": claim.claim_id,
                    "claim_version": claim.claim_version,
                    "human_review": claim.verification.human_review,
                    "reviewer_comment": claim.verification.reviewer_comment,
                }
            )

        claims_by_id = {c.claim_id: c for c in updated_claims}
        updated_recs = [
            evaluate_recommendation_gate(r, claims_by_id, db=db, export_mode=export_mode)
            for r in db.list_recommendations()
        ]
        for r in updated_recs:
            db.save_recommendation(r)

        publishable_claim_objs = [
            c
            for c in updated_claims
            if is_claim_publishable(c) and is_claim_exportable(c, db, export_mode)
        ]
        publishable_rec_objs = [r for r in updated_recs if r.publishable]
        publishable_claims = [c.model_dump() for c in publishable_claim_objs]
        publishable_recs = [r.model_dump() for r in publishable_rec_objs]
        excluded_claim_ids = [
            c.claim_id
            for c in updated_claims
            if not (is_claim_publishable(c) and is_claim_exportable(c, db, export_mode))
        ]

        audit_trail = AuditTrailExport(
            run_id=state["run_id"],
            plan_version=plan_version,
            report_version=report_version,
            report_content_sha256=expected_sha,
            export_mode=export_mode,
            reviewer_name=reviewer_name,
            reviewed_at=reviewed_at,
            claim_decisions=decision_records,
        )
        audit_path = env.write_text(
            f"exports/audit_trail_v{report_version}.json",
            audit_trail.model_dump_json(indent=2),
        )
        brief_obj = ResearchBrief.model_validate(state["brief"])
        plan_obj = ResearchPlan.model_validate(state["plan"])
        gap_records = list(state.get("gap_records") or [])
        if gap_records:
            export_gaps = build_export_gaps(gap_records, export_mode)
        else:
            export_gaps = [] if export_mode == "external_demo" else list(state.get("analysis_gaps") or [])

        if export_mode == "external_demo":
            pub_ev = db.list_evidence(exclude_internal=True)
            usable_pub = [e for e in pub_ev if _first_nonempty_line(env, e) is not None]
            if not usable_pub:
                export_status = "no_usable_evidence"
            elif len(usable_pub) < len(pub_ev):
                export_status = "partial_evidence"
            else:
                export_status = "complete"
        else:
            export_status = state.get("report_status", "complete")

        pub_sections = build_report_sections(
            brief_obj,
            plan_obj,
            publishable_claim_objs,
            publishable_rec_objs,
            export_gaps,
            export_mode=export_mode,
            executive_summary=None if export_mode == "external_demo" else state.get("executive_summary"),
        )
        has_internal_ev = any(
            e.sensitivity == "internal_only" for e in db.list_evidence(exclude_internal=False)
        )
        raw_written = state.get("written_report")
        if export_mode == "external_demo" and (has_internal_ev or excluded_claim_ids or not raw_written):
            pub_written_obj = ReportWriterAgent(llm_client=None).write_report(
                brief=brief_obj,
                plan=plan_obj,
                env=env,
                db=db,
                claims=publishable_claim_objs,
                recommendations=publishable_rec_objs,
                analysis_gaps=export_gaps,
                export_mode="external_demo",
                report_status=export_status,
            )
            pub_written_dict = pub_written_obj.model_dump()
        elif isinstance(raw_written, dict) and raw_written.get("sections"):
            from core.schemas import WrittenReport

            parsed_wr = WrittenReport.model_validate(raw_written)
            if export_mode == "external_demo":
                parsed_wr = sanitize_written_report_for_external(parsed_wr, brief_obj)
            pub_written_dict = parsed_wr.model_dump()
        else:
            pub_written_dict = ReportWriterAgent(llm_client=None).write_report(
                brief=brief_obj,
                plan=plan_obj,
                env=env,
                db=db,
                claims=publishable_claim_objs,
                recommendations=publishable_rec_objs,
                analysis_gaps=export_gaps,
                export_mode=export_mode,
                report_status=export_status,
            ).model_dump()

        pub_sections["written_report"] = pub_written_dict
        pub_trace = [] if export_mode == "external_demo" else list(state.get("agent_trace") or [])
        pub_sections["agent_trace"] = pub_trace
        pub_payload = {
            "run_id": state["run_id"],
            "plan_version": plan_version,
            "report_version": report_version,
            "report_content_sha256": expected_sha,
            "export_mode": export_mode,
            "report_status": export_status,
            "analysis_gaps": export_gaps,
            "brief": build_export_brief(brief_obj, export_mode),
            "report_sections": pub_sections,
            "written_report": pub_written_dict,
            "agent_trace": pub_trace,
            "published_claims": publishable_claims,
            "published_recommendations": publishable_recs,
            "excluded_claim_ids": excluded_claim_ids,
        }
        pub_path = env.write_text(
            f"exports/published_report_v{report_version}.json",
            json.dumps(pub_payload, ensure_ascii=False, indent=2),
        )
        out: Dict[str, Any] = {
            "audit_trail_path": str(audit_path),
            "published_report_path": str(pub_path),
            "publish_rejected_reason": None,
            "report_sections": pub_sections,
            "written_report": pub_written_dict,
        }
        if enable_html_workbench:
            pub_xlsx = export_worksheets_xlsx(
                env,
                db,
                output_rel_path=f"exports/published_worksheets_v{report_version}.xlsx",
                run_id=state["run_id"],
                brief_dict=brief_obj.model_dump(),
                plan_dict=plan_obj.model_dump(),
                report_version=report_version,
                export_mode=export_mode,
                only_publishable=True,
            )
            pub_docx = export_report_docx(
                env,
                db,
                output_rel_path=f"exports/published_report_v{report_version}.docx",
                run_id=state["run_id"],
                brief_dict=brief_obj.model_dump(),
                plan_dict=plan_obj.model_dump(),
                plan_version=plan_version,
                report_version=report_version,
                report_content_sha256=expected_sha,
                export_mode=export_mode,
                analysis_gaps=export_gaps,
                only_publishable=True,
                written_report=pub_written_dict,
            )
            pub_wb_path = export_workbench_html(
                env,
                db,
                output_rel_path=f"exports/published_workbench_v{report_version}.html",
                run_id=state["run_id"],
                brief_dict=brief_obj.model_dump(),
                plan_version=plan_version,
                report_version=report_version,
                report_content_sha256=expected_sha,
                export_mode=export_mode,
                report_status=export_status,
                analysis_gaps=export_gaps,
                isolation_meta=dict(state.get("isolation_meta") or {"backend_kind": env.backend_kind}),
                rewritten_prompt=str(state.get("rewritten_prompt") or ""),
                audit_trail=audit_trail.model_dump(),
                report_sections=pub_sections,
                plan_dict=plan_obj.model_dump(),
                xlsx_path=pub_xlsx,
                docx_path=pub_docx,
                only_publishable=True,
            )
            out["published_xlsx_path"] = str(pub_xlsx)
            out["published_docx_path"] = str(pub_docx)
            out["published_workbench_path"] = str(pub_wb_path)
        return out

    builder = StateGraph(SpecAuditState)
    builder.add_node("intent_planner", intent_planner_node)
    builder.add_node("plan_approval", plan_approval_node)
    builder.add_node("collector", collector_node)
    builder.add_node("analyst", analyst_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("verifier", verifier_node)
    builder.add_node("exporter", exporter_node)
    builder.add_node("human_review", human_review_node)

    builder.add_edge(START, "intent_planner")
    builder.add_edge("intent_planner", "plan_approval")
    builder.add_conditional_edges(
        "plan_approval",
        route_after_plan_approval,
        {"collector": "collector", END: END},
    )
    builder.add_edge("collector", "analyst")
    builder.add_edge("analyst", "synthesizer")
    # Hard single-channel confluence: synthesizer MUST go to verifier; no bypass edge to exporter.
    builder.add_edge("synthesizer", "verifier")
    builder.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {"synthesizer": "synthesizer", "exporter": "exporter"},
    )
    builder.add_edge("exporter", "human_review")
    builder.add_edge("human_review", END)

    return builder.compile(checkpointer=checkpointer, store=store)


def create_sqlite_checkpointer(env: LocalIsolatedEnv) -> Tuple[SqliteSaver, sqlite3.Connection]:
    """Create a durable SqliteSaver stored inside the run's isolated workspace."""
    ckpt_path = env.resolve_path("db/checkpoints.sqlite")
    conn = sqlite3.connect(str(ckpt_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


# Exported graph for LangGraph Studio / Server (langgraph.json); Studio attaches its own persistence.
studio_graph = build_specaudit_graph(checkpointer=None)
