"""Intent recognition and SWE-agent style YAML prompt rewriting."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, cast

import yaml

from core.extractor import wrap_untrusted_text
from core.llm import LLMUnavailableError, StructuredLLMClient
from core.prompts import PromptRegistry
from core.schemas import (
    ClarificationQuestion,
    IntentRecognitionResult,
    ResearchScenario,
)

DEFAULT_CATEGORIES_PATH = Path(__file__).resolve().parent.parent / "configs" / "categories.yaml"

_VAGUE_PATTERNS = (
    "表现不佳",
    "不太行",
    "不行",
    "差",
    "对比一下",
    "看看怎么样",
    "分析一下",
    "帮我看看",
    "怎么样",
    "什么问题",
    "优化体验",
)

_CONCRETE_METRIC_TOKENS = (
    "120hz",
    "ltpo",
    "发热",
    "掉帧",
    "续航",
    "快充",
    "价格",
    "价差",
    "普及率",
    "长焦",
    "影像",
    "拍照",
    "口碑",
    "屏幕",
    "电池",
    "散热",
    "kano",
    "定价",
    "差评",
    "退货",
    "竞品",
)

_MODEL_ALIASES: List[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:xiaomi|小米)\s*15\s*ultra\b", re.IGNORECASE), "Xiaomi 15 Ultra"),
    (re.compile(r"(?:xiaomi|小米)\s*15\s*pro\b", re.IGNORECASE), "Xiaomi 15 Pro"),
    (re.compile(r"(?:xiaomi|小米)\s*15\b(?!\s*(?:pro|ultra|s)\b)", re.IGNORECASE), "Xiaomi 15"),
    (re.compile(r"(?:oppo\s*)?find\s*x8\s*pro\b", re.IGNORECASE), "OPPO Find X8 Pro"),
    (re.compile(r"(?:oppo\s*)?find\s*x8\b(?!\s*(?:pro|ultra)\b)", re.IGNORECASE), "OPPO Find X8"),
    (re.compile(r"(?:vivo\s*)?x200\s*pro\b", re.IGNORECASE), "vivo X200 Pro"),
    (re.compile(r"(?:vivo\s*)?x200\b(?!\s*(?:pro|ultra|mini)\b)", re.IGNORECASE), "vivo X200"),
    (re.compile(r"\bPhoneA\b", re.IGNORECASE), "PhoneA"),
    (re.compile(r"\bPhoneB\b", re.IGNORECASE), "PhoneB"),
    (re.compile(r"\bPhoneC\b", re.IGNORECASE), "PhoneC"),
]

_GENERIC_MODEL_RE = re.compile(
    r"\b(?:Apple\s+iPhone|Xiaomi|Redmi|OPPO|vivo|OnePlus|iPhone|Huawei|Honor|Samsung|Phone)"
    r"(?:\s+[A-Za-z0-9+]+){1,3}\b",
    re.IGNORECASE,
)

_PRICE_BAND_RE = re.compile(
    r"(?:中国大陆|国内|CN|全球|海外)?\s*\d{3,5}\s*[-~～至到]\s*\d{3,5}\s*元(?:价位段|档|区间|旗舰市场)?",
    re.IGNORECASE,
)

_CONCEPT_SKU_MARKERS = (
    "暂定",
    "待定",
    "待定义",
    "未定",
    "概念",
    "拟立项",
    "规划",
    "新机",
    "新品",
    "工程机",
    "原型",
    "未命名",
    "待推导",
    "未知",
    "假想",
    "目标机型",
    "无特定本品",
    "internal_",
)

_KNOWN_COMMERCIAL_BRAND_RE = re.compile(
    r"(?:apple|iphone|xiaomi|小米|redmi|红米|oppo|find\b|reno\b|oneplus|一加|"
    r"realme|真我|vivo|iqoo|huawei|华为|mate\b|pura\b|nova\s*\d|honor|荣耀|"
    r"magic\b|samsung|三星|galaxy|meizu|魅族|nubia|努比亚|红魔|moto|motorola|"
    r"sony|google|pixel|nothing|phone[abc]\b)",
    re.IGNORECASE,
)

_EXPLORE_SPEC_CONTEXT_TOKENS = (
    "确定新品",
    "确定参数",
    "确定配置",
    "探索新品",
    "探索参数",
    "无法确定",
    "未确定",
    "还没定",
    "不知道什么配置",
    "反推",
    "推导参数",
    "定义新品",
    "新品定义",
    "做什么配置",
    "立项",
)


def is_hypothetical_concept_sku(
    sku_name: str,
    *,
    role: str = "",
    scenario: str = "",
    our_product: str = "",
    context_text: str = "",
) -> bool:
    """Return True if ``sku_name`` represents an unreleased/undetermined concept product rather than a real competitor."""
    clean = " ".join(str(sku_name or "").split())
    if not clean:
        return True
    low = clean.lower()
    if any(marker in low for marker in _CONCEPT_SKU_MARKERS):
        return True
    if role == "待推导新品目标":
        return True
    if _KNOWN_COMMERCIAL_BRAND_RE.search(clean) is None:
        ctx_low = str(context_text or "").lower()
        our_low = " ".join(str(our_product or "").lower().split())
        if (
            scenario == "new_product_pitch"
            or any(tok in ctx_low for tok in _EXPLORE_SPEC_CONTEXT_TOKENS)
            or (our_low and low == our_low)
        ):
            return True
    return False


def _extract_target_market(text: str, existing: Optional[str] = None) -> str:
    if existing and str(existing).strip():
        return str(existing).strip()
    m = _PRICE_BAND_RE.search(text or "")
    if m:
        return " ".join(m.group(0).split())
    if any(tok in (text or "") for tok in ("中国大陆", "国内", "国行")):
        return "中国大陆市场"
    return "目标价位段市场"


def _load_category_context(categories_path: Optional[Path] = None) -> str:
    path = Path(categories_path) if categories_path else DEFAULT_CATEGORIES_PATH
    if not path.exists():
        return "smartphone (CN 3500-4500 元价位段)"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return json.dumps(data, ensure_ascii=False)


def _extract_models(text: str) -> List[str]:
    found: List[str] = []
    remaining = text
    for pattern, canonical in _MODEL_ALIASES:
        if pattern.search(remaining):
            if canonical not in found:
                found.append(canonical)
            remaining = pattern.sub(" ", remaining)
    for match in _GENERIC_MODEL_RE.findall(remaining):
        normalized = " ".join(match.split())
        low = normalized.lower()
        if all(low != existing.lower() and low not in existing.lower() for existing in found):
            found.append(normalized)
    return found


def _infer_scenario(text: str, explicit: Optional[str] = None) -> Optional[ResearchScenario]:
    if explicit in {"feature_launch", "new_product_pitch", "post_launch_review"}:
        return cast(ResearchScenario, explicit)
    lowered = text.lower()
    if any(
        tok in lowered
        for tok in (
            "立项",
            "新机",
            "新品",
            "策划",
            "kano",
            "new_product_pitch",
            "新品定义",
            "产品定义",
            "确定参数",
            "确定配置",
            "探索参数",
            "反推",
            "选型",
            "做什么配置",
            "参数定义",
        )
    ):
        return "new_product_pitch"
    if any(tok in lowered for tok in ("复盘", "上市后", "表现不佳", "差评", "post_launch", "投诉", "口碑下滑")):
        return "post_launch_review"
    if any(
        tok in lowered
        for tok in (
            "卖点",
            "特性",
            "120hz",
            "ltpo",
            "高刷",
            "长焦",
            "快充",
            "对比",
            "调研",
            "竞品",
            "feature_launch",
        )
    ):
        return "feature_launch"
    return None


_SCENARIO_ZH_LABELS: Dict[str, str] = {
    "feature_launch": "功能上线评估",
    "new_product_pitch": "新品立项策划",
    "post_launch_review": "上市后产品复盘",
}


def normalize_scenario(value: Optional[str]) -> Optional[ResearchScenario]:
    """Map either English enum key or Chinese scenario description to canonical ResearchScenario."""
    raw = str(value or "").strip()
    if not raw:
        return None
    low = raw.lower()
    for valid in ("feature_launch", "new_product_pitch", "post_launch_review"):
        if valid in low:
            return valid
    if any(tok in raw for tok in ("新机立项", "新品立项", "立项策划", "立项")):
        return "new_product_pitch"
    if any(tok in raw for tok in ("上市后复盘", "上市复盘", "产品复盘", "复盘")):
        return "post_launch_review"
    if any(tok in raw for tok in ("特性上市", "功能上线", "卖点评估", "特性评估")):
        return "feature_launch"
    return None


def _sanitize_our_product_options(candidates: List[str]) -> List[str]:
    cleaned: List[str] = []
    for raw in candidates:
        name = " ".join(str(raw or "").split())
        if not name or name.lower() in {"phonea", "phoneb", "phonec"}:
            continue
        if name not in cleaned:
            cleaned.append(name)
    return cleaned or ["Xiaomi 15", "OPPO Find X8", "vivo X200"]


def build_rewritten_prompt(
    *,
    raw_request: str,
    our_product: Optional[str],
    scenario: Optional[str],
    core_decision: Optional[str],
    candidate_skus: List[str],
    target_market: str,
    focus_metrics: List[str],
) -> str:
    """Build a deterministic SWE-agent-style structured research instruction."""
    sku_text = "、".join(candidate_skus) if candidate_skus else "待补全候选机型"
    focus_text = "、".join(focus_metrics) if focus_metrics else "核心规格、同口径首发价差、关键卖点普及率及高频真实反馈"
    scen_zh = _SCENARIO_ZH_LABELS.get(str(scenario or ""), str(scenario or "待确认"))
    return (
        f"【竞品调研结构化简报】\n"
        f"- 业务场景: {scen_zh}\n"
        f"- 我方基准机型: {our_product or '待确认'}\n"
        f"- 对比样本范围: {sku_text}（目标市场: {target_market}）\n"
        f"- 核心决策问题: {core_decision or raw_request.strip()}\n"
        f"- 重点核查维度: {focus_text}\n"
        f"- 执行口径约束: 仅限权威信源白名单域名采集；保持价格与评论同口径校验；所有数值须由核算底稿生成并核查真实反例与体验落差。"
    )


def _heuristic_intent(
    raw_request: str,
    existing_brief: Dict[str, Any],
    candidate_skus_hint: Optional[List[str]] = None,
) -> IntentRecognitionResult:
    text = (raw_request or "").strip()
    lowered = text.lower()

    extracted_models = _extract_models(text)
    for hint in candidate_skus_hint or []:
        if hint and hint not in extracted_models:
            extracted_models.append(hint)

    scenario = _infer_scenario(text, existing_brief.get("scenario"))
    target_market = _extract_target_market(text, existing_brief.get("target_market"))
    target_users = str(existing_brief.get("target_users") or "主流换机用户")
    audience = str(existing_brief.get("audience") or "产品评审会（PM / MI）")
    constraints = list(existing_brief.get("constraints") or [])

    our_product = existing_brief.get("our_product")
    if not our_product:
        if scenario == "new_product_pitch" and (
            any(tok in lowered for tok in _EXPLORE_SPEC_CONTEXT_TOKENS) or not extracted_models
        ):
            our_product = f"{target_market}待定义新品"
        elif extracted_models:
            our_product = extracted_models[0]
        elif scenario == "new_product_pitch":
            our_product = f"{target_market}待定义新品"

    if our_product and not is_hypothetical_concept_sku(
        str(our_product),
        scenario=str(scenario or ""),
        our_product=str(our_product),
        context_text=text,
    ):
        if our_product not in extracted_models:
            extracted_models.insert(0, str(our_product))

    focus_metrics: List[str] = []
    for label, tokens in (
        ("120Hz LTPO 高刷普及率", ("120hz", "ltpo", "高刷", "屏幕")),
        ("同口径官方首发价差", ("价差", "价格", "定价", "多少钱")),
        ("重负载发热与掉帧体验", ("发热", "掉帧", "重负载", "散热", "游戏", "体验", "口碑")),
        ("电池续航与快充规格", ("电池", "续航", "快充")),
        ("影像长焦能力", ("影像", "长焦", "拍照")),
    ):
        if any(tok in lowered for tok in tokens):
            focus_metrics.append(label)
    if not focus_metrics and any(tok in lowered for tok in ("配置", "对比", "调研", "旗舰")):
        focus_metrics = ["核心硬件规格对比", "同口径首发价差", "120Hz LTPO 普及率", "重负载体验口碑"]

    has_vague_phrase = any(p in lowered for p in _VAGUE_PATTERNS)
    has_concrete_metric = any(tok in lowered for tok in _CONCRETE_METRIC_TOKENS)

    core_decision = existing_brief.get("core_decision")
    if not core_decision:
        if has_vague_phrase and not has_concrete_metric:
            core_decision = None
        elif text and len(text) >= 8:
            core_decision = text

    questions: List[ClarificationQuestion] = []
    reasons: List[str] = []

    if not our_product:
        reasons.append("未能从输入中确定我方基准机型")
        questions.append(
            ClarificationQuestion(
                field="our_product",
                question="请选择本次调研的基准机型",
                options=_sanitize_our_product_options(extracted_models),
                allow_custom=True,
            )
        )

    if not scenario:
        reasons.append("未能明确本次竞品调研所属业务场景")
        questions.append(
            ClarificationQuestion(
                field="scenario",
                question="请选择本次调研的核心业务场景",
                options=[
                    "特性上市评估（对比卖点普及度、价差与体验落差）",
                    "新机立项策划（对标配置梯度与机会点）",
                    "上市后复盘（排查口碑问题与价格防线）",
                ],
                allow_custom=False,
            )
        )

    if not core_decision:
        reasons.append("核心决策目标较宽泛（例如仅提及“表现不佳”或缺乏明确指标口径）")
        questions.append(
            ClarificationQuestion(
                field="core_decision",
                question="请补充本次需要重点回答的核心决策问题",
                options=[
                    "排查上市首月高负载发热掉帧与核心体验差评原因",
                    "核查同价位官方首发价防线与 120Hz LTPO 配置普及度",
                    "评估核心规格梯度、续航影像差异与立项/改版优先级",
                ],
                allow_custom=True,
            )
        )

    if len(extracted_models) < 2 and not existing_brief.get("_skip_sku_clarification"):
        reasons.append("至少需要 2 台对比机型才能进行竞品横向核查")
        suggestions = ["Xiaomi 15, OPPO Find X8, vivo X200"]
        questions.append(
            ClarificationQuestion(
                field="candidate_skus",
                question="请补充本次需要纳入对比的候选竞品机型列表（逗号分隔）",
                options=suggestions,
                allow_custom=True,
            )
        )

    needs_clarification = bool(questions)
    rewritten_prompt = build_rewritten_prompt(
        raw_request=text,
        our_product=our_product,
        scenario=scenario,
        core_decision=core_decision,
        candidate_skus=extracted_models,
        target_market=target_market,
        focus_metrics=focus_metrics,
    )

    return IntentRecognitionResult(
        our_product=our_product,
        scenario=scenario,
        core_decision=core_decision,
        target_market=target_market,
        target_users=target_users,
        audience=audience,
        candidate_skus=extracted_models,
        focus_metrics=focus_metrics,
        constraints=constraints,
        rewritten_prompt=rewritten_prompt,
        needs_clarification=needs_clarification,
        clarification_reason="；".join(reasons),
        clarification_questions=questions,
        confidence=0.45 if needs_clarification else 0.88,
        provider_used="heuristic_fallback",
    )


def recognize_and_rewrite_intent(
    raw_request: str,
    *,
    existing_brief: Optional[Dict[str, Any]] = None,
    candidate_skus_hint: Optional[List[str]] = None,
    llm_client: Optional[StructuredLLMClient] = None,
    prompt_registry: Optional[PromptRegistry] = None,
    categories_path: Optional[Path] = None,
    fail_fast: bool = False,
) -> IntentRecognitionResult:
    """Parse user intent and rewrite prompt via SWE-agent YAML template + LLM."""
    brief_ctx = dict(existing_brief or {})
    registry = prompt_registry or PromptRegistry()
    client = llm_client or StructuredLLMClient()

    template = registry.get("intent_rewrite")
    isolated_raw_request, _nonce = wrap_untrusted_text(raw_request or "")
    system_prompt, user_prompt = template.render(
        {
            "category_context": _load_category_context(categories_path),
            "raw_request": isolated_raw_request,
            "existing_brief_json": json.dumps(brief_ctx, ensure_ascii=False),
        }
    )

    if client.active_provider is not None:
        try:
            payload = client.complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                tools=None,
                temperature=0.0,
            )
            provider = str(payload.pop("_provider", client.active_provider))
            reasoning_txt = str(payload.pop("_reasoning_content", "") or "")
            raw_scen = payload.get("scenario")
            if raw_scen is not None and str(raw_scen).strip():
                norm_scen = normalize_scenario(str(raw_scen))
                resolved_scenario: Any = norm_scen if norm_scen is not None else raw_scen
            else:
                resolved_scenario = _infer_scenario(raw_request, brief_ctx.get("scenario"))
            resolved_market = _extract_target_market(
                raw_request,
                str(payload.get("target_market") or brief_ctx.get("target_market") or ""),
            )
            resolved_our = payload.get("our_product") or brief_ctx.get("our_product")
            if resolved_scenario == "new_product_pitch" and not resolved_our:
                resolved_our = f"{resolved_market}待定义新品"

            merged_skus = list(payload.get("candidate_skus") or [])
            for hint in candidate_skus_hint or []:
                if hint and hint not in merged_skus:
                    merged_skus.append(hint)
            real_merged = [
                str(s)
                for s in merged_skus
                if str(s).strip()
                and not is_hypothetical_concept_sku(
                    str(s),
                    scenario=str(resolved_scenario or ""),
                    our_product=str(resolved_our or ""),
                    context_text=raw_request,
                )
            ]
            if real_merged:
                merged_skus = real_merged

            payload["our_product"] = resolved_our
            payload["scenario"] = resolved_scenario
            if brief_ctx.get("core_decision") and not payload.get("core_decision"):
                payload["core_decision"] = brief_ctx["core_decision"]

            questions_raw = payload.get("clarification_questions") or []
            questions = [
                q if isinstance(q, ClarificationQuestion) else ClarificationQuestion(**q)
                for q in questions_raw
                if isinstance(q, (dict, ClarificationQuestion))
            ]
            sanitized_questions: List[ClarificationQuestion] = []
            for q in questions:
                if resolved_scenario == "new_product_pitch" and q.field == "our_product" and resolved_our:
                    continue
                clean_opts = [
                    opt
                    for opt in q.options
                    if str(opt).strip().lower() not in {"phonea", "phoneb", "phonec"}
                ]
                if q.field == "our_product":
                    sku_opts = [
                        s
                        for s in merged_skus
                        if str(s).strip()
                        and str(s).strip().lower() not in {"phonea", "phoneb", "phonec"}
                    ]
                    if sku_opts:
                        clean_opts = list(dict.fromkeys(sku_opts))
                    elif not clean_opts:
                        clean_opts = _sanitize_our_product_options(merged_skus)
                    q = ClarificationQuestion(
                        field="our_product",
                        question="请选择本次调研的基准机型",
                        options=clean_opts,
                        allow_custom=q.allow_custom,
                    )
                else:
                    clean_q_text = (
                        q.question.replace("（our_product）", "")
                        .replace("(our_product)", "")
                        .replace("（core_decision）", "")
                        .replace("(core_decision)", "")
                        .strip()
                    )
                    q = ClarificationQuestion(
                        field=q.field,
                        question=clean_q_text,
                        options=clean_opts,
                        allow_custom=q.allow_custom,
                    )
                sanitized_questions.append(q)
            questions = sanitized_questions
            rewritten = str(payload.get("rewritten_prompt") or "").strip()
            if not rewritten:
                rewritten = build_rewritten_prompt(
                    raw_request=raw_request,
                    our_product=resolved_our,
                    scenario=resolved_scenario,
                    core_decision=payload.get("core_decision"),
                    candidate_skus=merged_skus,
                    target_market=resolved_market,
                    focus_metrics=list(payload.get("focus_metrics") or []),
                )
            needs_clarify = bool(payload.get("needs_clarification", False))
            if resolved_scenario == "new_product_pitch" and resolved_our and not questions:
                needs_clarify = False
            return IntentRecognitionResult(
                our_product=resolved_our,
                scenario=resolved_scenario,
                core_decision=payload.get("core_decision"),
                target_market=resolved_market,
                target_users=str(payload.get("target_users") or brief_ctx.get("target_users") or "主流换机用户"),
                audience=str(payload.get("audience") or brief_ctx.get("audience") or "产品评审会（PM / MI）"),
                candidate_skus=merged_skus,
                focus_metrics=list(payload.get("focus_metrics") or []),
                constraints=list(payload.get("constraints") or brief_ctx.get("constraints") or []),
                rewritten_prompt=rewritten,
                needs_clarification=needs_clarify,
                clarification_reason=str(payload.get("clarification_reason") or ""),
                clarification_questions=questions,
                confidence=float(payload.get("confidence") or 0.9),
                provider_used=provider,
                reasoning_content=reasoning_txt,
            )
        except (LLMUnavailableError, ValueError, KeyError, TypeError):
            if fail_fast:
                raise
    elif fail_fast:
        raise LLMUnavailableError("未配置可用大模型 API Key，严格模式禁止退回启发式兜底。")

    return _heuristic_intent(
        raw_request=raw_request,
        existing_brief=brief_ctx,
        candidate_skus_hint=candidate_skus_hint,
    )


def apply_clarification_answers(
    base_result: IntentRecognitionResult,
    answers: Dict[str, Any],
) -> IntentRecognitionResult:
    """Merge user clarification popup answers back into IntentRecognitionResult."""
    updated = base_result.model_copy(deep=True)
    if answers.get("our_product"):
        updated.our_product = str(answers["our_product"]).strip()
    if answers.get("scenario"):
        normalized = normalize_scenario(str(answers["scenario"]))
        if normalized is not None:
            updated.scenario = normalized
    if answers.get("core_decision"):
        updated.core_decision = str(answers["core_decision"]).strip()
    if answers.get("target_market"):
        updated.target_market = str(answers["target_market"]).strip()
    if answers.get("candidate_skus"):
        raw_skus = answers["candidate_skus"]
        if isinstance(raw_skus, str):
            parsed = [s.strip() for s in re.split(r"[,，、;；]+", raw_skus) if s.strip()]
        else:
            parsed = [str(s).strip() for s in raw_skus if str(s).strip()]
        if parsed:
            updated.candidate_skus = parsed

    if updated.our_product and updated.our_product not in updated.candidate_skus:
        updated.candidate_skus.insert(0, updated.our_product)

    updated.rewritten_prompt = build_rewritten_prompt(
        raw_request=updated.core_decision or "",
        our_product=updated.our_product,
        scenario=updated.scenario,
        core_decision=updated.core_decision,
        candidate_skus=updated.candidate_skus,
        target_market=updated.target_market,
        focus_metrics=updated.focus_metrics,
    )
    updated.needs_clarification = not bool(updated.our_product and updated.scenario and updated.core_decision)
    return updated


def assign_scenario_candidate_skus(
    scenario: str,
    sku_names: List[str],
    our_product: str,
) -> List[Dict[str, str]]:
    """Build scenario-specific roles and selection rationales for the same set of candidate SKUs."""
    deduped: List[str] = []
    for raw in sku_names:
        name = " ".join(raw.split())
        if not name:
            continue
        low = name.lower()
        merged = False
        for i, existing in enumerate(deduped):
            ex_low = existing.lower()
            if low == ex_low or ex_low.endswith(" " + low):
                merged = True
                break
            if low.endswith(" " + ex_low):
                deduped[i] = name
                merged = True
                break
        if not merged:
            deduped.append(name)

    anchor_low = " ".join((our_product or "").lower().split())
    any_anchor_matched = bool(anchor_low) and any(
        (
            s.lower() == anchor_low
            or s.lower().endswith(" " + anchor_low)
            or anchor_low.endswith(" " + s.lower())
        )
        for s in deduped
    )
    entries: List[Dict[str, str]] = []
    for idx, sku in enumerate(deduped):
        sku_low = sku.lower()
        exact_anchor = bool(anchor_low) and (
            sku_low == anchor_low or sku_low.endswith(" " + anchor_low) or anchor_low.endswith(" " + sku_low)
        )
        is_anchor = exact_anchor if scenario == "new_product_pitch" else (idx == 0 or exact_anchor)
        if scenario == "new_product_pitch":
            if is_anchor:
                entries.append(
                    {
                        "sku_name": sku,
                        "role": "拟立项产品概念锚点",
                        "selection_reason": "作为拟立项产品在目标价位带内的价格与核心参数立项基线。",
                    }
                )
            elif idx == 0 or (any_anchor_matched and idx == 1):
                entries.append(
                    {
                        "sku_name": sku,
                        "role": "同价位现用替代主力",
                        "selection_reason": "代表目标用户当前优先选购的同价位主力替代机型，用于识别 Kano 基本项门槛。",
                    }
                )
            elif not any_anchor_matched and idx == 1:
                entries.append(
                    {
                        "sku_name": sku,
                        "role": "核心体验对标标杆",
                        "selection_reason": "同价位高关注度主力竞品，用于横向拆解续航、屏幕与定价取舍。",
                    }
                )
            else:
                entries.append(
                    {
                        "sku_name": sku,
                        "role": "配置梯度天花板标杆",
                        "selection_reason": "用于划定同档续航/屏幕配置上限与差异化立项突破口。",
                    }
                )
        elif scenario == "post_launch_review":
            if is_anchor:
                entries.append(
                    {
                        "sku_name": sku,
                        "role": "上市复盘主体机型",
                        "selection_reason": "待复盘的已上市产品主体，用于对齐首发价防线、配置水位线与用户口碑偏差。",
                    }
                )
            else:
                entries.append(
                    {
                        "sku_name": sku,
                        "role": "上市同期直接分流竞品",
                        "selection_reason": "上市同窗口价格与人群高度重叠的直接分流竞品，用于拆解外部竞争挤压与替代解释。",
                    }
                )
        else:
            if is_anchor:
                entries.append(
                    {
                        "sku_name": sku,
                        "role": "我方特性上线基准对照" if sku == our_product else "同价位直接对照",
                        "selection_reason": "用于锚定拟上线核心卖点在同价位段的普及基线与定价空间。",
                    }
                )
            else:
                entries.append(
                    {
                        "sku_name": sku,
                        "role": "同价位特性对照标杆",
                        "selection_reason": "具备明确规格与重负载口碑样本的同价位直接竞品，用于核查宣传落差。",
                    }
                )
    return entries


def build_scenario_sub_questions(
    scenario: str,
    *,
    focus_metrics: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Build tailored sub-questions per v2.1 business scenario while preserving deterministic calculation IDs."""
    _ = focus_metrics
    if scenario == "new_product_pitch":
        return [
            {"id": "sq_spec", "question": "核心配置梯度与主力替代机型基线规格对标"},
            {"id": "sq_price", "question": "同口径首发价格带定位空间分析"},
            {"id": "sq_coverage", "question": "同档竞品 120Hz LTPO 基础门槛属性与 Kano 初步假设评估"},
            {"id": "sq_battery_gradient", "question": "同档竞品电池容量梯度跨度与续航差异化空间测算"},
            {"id": "sq_gap", "question": "基于重负载体验痛点的 Kano 兴奋点与低成本概念验证机会（禁外推销量预测）"},
        ]
    if scenario == "post_launch_review":
        return [
            {"id": "sq_spec", "question": "已上市产品与直接分流竞品核心硬件竞争力复核"},
            {"id": "sq_price", "question": "同口径官方首发价防线与竞品价差偏移分析"},
            {"id": "sq_coverage", "question": "同期竞品 120Hz LTPO 基础配置达标率复盘"},
            {"id": "sq_battery_gradient", "question": "同期竞品电池容量梯度对比与续航规格落差测算"},
            {"id": "sq_gap", "question": "上市后重负载口碑偏差与替代归因排查（显式列出内部销退数据缺口）"},
        ]
    return [
        {"id": "sq_spec", "question": "核心硬件基准规格对比"},
        {"id": "sq_price", "question": "同口径存储版本价差梯度分析"},
        {"id": "sq_coverage", "question": "入选样本内 120Hz LTPO 支持度统计"},
        {"id": "sq_gap", "question": "高刷卖点与真实重负载体验落差核查"},
    ]
