"""Conversational Intent Router & Exploration Advisor separating free chat from gated report pipelines."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence

from core.db import RunDatabase
from core.intent import _extract_models, normalize_scenario
from core.llm import StructuredLLMClient
from core.prompts import PromptRegistry
from core.search import AuthoritativeSourceSearcher
from core.writer_agent import strip_internal_ref_tokens

TurnAction = Literal["chat_or_explore", "propose_plan", "revise_report"]

_CHITCHAT_RE = re.compile(
    r"^(?:你?真?棒|很棒|不错|太棒了|太好了|辛苦了?|谢谢你?|感谢|多谢|你好|hi|hello|ok|好的|收到|明白了|知道了|赞+|666|哈哈+|牛+)[！!。.~～\s]*$",
    re.IGNORECASE,
)
_ADD_MODEL_VERBS = ("加进来", "加上", "加入", "补充", "新增", "换成", "换个", "带上", "纳入", "再比")
_EDIT_REPORT_VERBS = (
    "修改",
    "重写",
    "精简",
    "缩短",
    "压缩",
    "润色",
    "改写",
    "改一下",
    "改得",
    "补充进报告",
    "并入报告",
    "写进报告",
    "更新报告",
    "调整报告",
    "去掉",
    "删掉",
)
_EXPLORE_CUES = (
    "不确定",
    "不知道",
    "先聊聊",
    "先讨论",
    "先搜",
    "先查",
    "有哪些",
    "什么机型",
    "推荐",
    "帮我看看最近",
    "思路",
    "怎么选",
    "聊一聊",
)
_EXPLICIT_REPORT_CUES = (
    "出报告",
    "生成报告",
    "生成一份",
    "生成调研计划",
    "生成研究计划",
    "制定计划",
    "开始调研",
    "完整报告",
    "评估报告",
    "复盘报告",
    "立项报告",
    "竞品报告",
)


@dataclass
class RouterDecision:
    """Structured routing verdict for a single conversational user turn."""

    action: TurnAction
    needs_quick_search: bool = False
    search_queries: List[str] = field(default_factory=list)
    search_sku_hint: str = ""
    reason: str = ""
    reasoning_content: str = ""


@dataclass
class AdvisorResponse:
    """Natural conversational response returned during free exploration or Q&A."""

    reply: str
    suggested_plan: Optional[Dict[str, Any]] = None
    search_hits: List[Dict[str, Any]] = field(default_factory=list)
    reasoning_content: str = ""


def classify_turn_intent(
    user_message: str,
    *,
    has_existing_report: bool,
    existing_skus: Sequence[str] = (),
    chat_history: Sequence[Dict[str, Any]] = (),
    llm_client: Optional[StructuredLLMClient] = None,
    prompt_registry: Optional[PromptRegistry] = None,
) -> RouterDecision:
    """Classify a user message into chat_or_explore, propose_plan, or revise_report."""
    msg = str(user_message or "").strip()
    if not msg:
        return RouterDecision(action="chat_or_explore", reason="空输入")

    # Fast deterministic guardrail: unmistakable greetings / praise never mutate reports or trigger search.
    if _CHITCHAT_RE.match(msg):
        return RouterDecision(
            action="chat_or_explore",
            needs_quick_search=False,
            reason="日常礼貌交流或正向反馈，直接聊天回复。",
        )

    existing_lower = {s.strip().lower() for s in existing_skus if str(s).strip()}
    mentioned_models = _extract_models(msg)
    new_models = [m for m in mentioned_models if m.lower() not in existing_lower]

    # Guardrail: when a report exists and user asks to add new models, always go through incremental plan approval.
    if has_existing_report and new_models and any(v in msg for v in _ADD_MODEL_VERBS + ("对比", "比较")):
        return RouterDecision(
            action="propose_plan",
            needs_quick_search=False,
            reason=f"检测到新增对比机型 {', '.join(new_models)}，需先经您确认增补计划后再执行检索。",
        )

    client = llm_client or StructuredLLMClient()
    registry = prompt_registry or PromptRegistry()

    if client.active_provider is not None:
        try:
            tpl = registry.get("conversation_router")
            compact_hist = [
                {"role": m.get("role"), "text": str(m.get("text") or "")[:200]}
                for m in list(chat_history)[-6:]
            ]
            sys_p, usr_p = tpl.render(
                {
                    "user_message": msg,
                    "has_existing_report": "true" if has_existing_report else "false",
                    "existing_skus_json": json.dumps(list(existing_skus), ensure_ascii=False),
                    "chat_history_json": json.dumps(compact_hist, ensure_ascii=False),
                }
            )
            payload = client.complete_json(
                system_prompt=sys_p,
                user_prompt=usr_p,
                tools=None,
                temperature=0.0,
            )
            raw_action = str(payload.get("action") or "chat_or_explore").strip()
            if raw_action not in {"chat_or_explore", "propose_plan", "revise_report"}:
                raw_action = "chat_or_explore"
            if not has_existing_report and raw_action == "revise_report":
                raw_action = "propose_plan"
            # Enforce user approval gate when adding new models to an existing report.
            if has_existing_report and new_models and raw_action == "revise_report":
                raw_action = "propose_plan"
            queries = [str(q).strip() for q in (payload.get("search_queries") or []) if str(q).strip()][:2]
            return RouterDecision(
                action=raw_action,  # type: ignore[arg-type]
                needs_quick_search=bool(payload.get("needs_quick_search", False)),
                search_queries=queries,
                search_sku_hint=str(payload.get("search_sku_hint") or "").strip(),
                reason=str(payload.get("reason") or "").strip(),
                reasoning_content=str(payload.get("_reasoning_content") or "").strip(),
            )
        except Exception:
            pass

    # Deterministic offline / fallback router
    if has_existing_report:
        if any(verb in msg for verb in _EDIT_REPORT_VERBS):
            return RouterDecision(
                action="revise_report",
                needs_quick_search=False,
                reason="识别为针对当前报告的明确文本/结构修订指令。",
            )
        asks_fact = any(tok in msg for tok in ("?", "？", "为什么", "多少", "哪", "怎么", "谁"))
        return RouterDecision(
            action="chat_or_explore",
            needs_quick_search=asks_fact and bool(new_models),
            search_queries=[msg[:60]] if (asks_fact and bool(new_models)) else [],
            search_sku_hint=new_models[0] if new_models else (list(existing_skus)[0] if existing_skus else ""),
            reason="识别为针对现有报告的提问或探讨，先直接交流解答（不改写原报告）。",
        )

    # Pre-report routing
    wants_explicit_report = any(cue in msg for cue in _EXPLICIT_REPORT_CUES)
    is_exploratory = any(cue in msg for cue in _EXPLORE_CUES)
    if wants_explicit_report or (len(mentioned_models) >= 2 and not is_exploratory and "？" not in msg and "?" not in msg):
        return RouterDecision(
            action="propose_plan",
            needs_quick_search=False,
            reason="研究目标与对比方向已明确，制定研究计划供您确认。",
        )

    price_or_market = bool(re.search(r"\d{4}\s*[-–到至~]\s*\d{4}|\d{4}\s*元|旗舰|中端|新机|轻薄|续航|对比", msg))
    return RouterDecision(
        action="chat_or_explore",
        needs_quick_search=is_exploratory or price_or_market,
        search_queries=[msg[:80]] if (is_exploratory or price_or_market) else [],
        search_sku_hint=mentioned_models[0] if mentioned_models else "",
        reason="需求尚在探索阶段，先检索市场线索并直接与您交流确认方向。",
    )


def _quick_search(
    searcher: Optional[AuthoritativeSourceSearcher],
    decision: RouterDecision,
    existing_skus: Sequence[str],
) -> List[Dict[str, Any]]:
    """Run at most 2 lightweight searches without writing persistent research snapshots."""
    if searcher is None or not decision.needs_quick_search:
        return []
    queries = list(decision.search_queries or [])[:2]
    sku_hint = decision.search_sku_hint or (list(existing_skus)[0] if existing_skus else "主流智能手机")
    if not queries:
        queries = [f"{sku_hint} 参数 价格 用户口碑"]

    provider = searcher.resolve_provider()
    hits_out: List[Dict[str, Any]] = []
    if provider in {"deepseek", "tavily", "serper"}:
        for q in queries[:2]:
            try:
                if provider == "deepseek":
                    hits = searcher._search_deepseek(sku_hint, "review", q, ori_question=q)
                elif provider == "tavily":
                    hits = searcher._search_tavily(sku_hint, "review", q)
                else:
                    hits = searcher._search_serper(sku_hint, "review", q)
                for h in hits[:4]:
                    hits_out.append(
                        {
                            "title": h.title,
                            "domain": h.domain,
                            "url": h.url,
                            "snippet": (h.snapshot_text or h.snippet or "")[:600],
                        }
                    )
            except Exception:
                continue
    elif sku_hint:
        for fx in searcher.registry.get_offline_fixtures(sku_hint)[:3]:
            hits_out.append(
                {
                    "title": str(fx.get("title") or sku_hint),
                    "domain": str(fx.get("channel") or "official"),
                    "url": str(fx.get("url") or ""),
                    "snippet": str(fx.get("snapshot_text") or "")[:400],
                }
            )
    return hits_out[:6]


def run_advisor_turn(
    user_message: str,
    *,
    decision: RouterDecision,
    has_existing_report: bool,
    state: Dict[str, Any],
    db: Optional[RunDatabase],
    chat_history: Sequence[Dict[str, Any]] = (),
    memory_hint: str = "",
    llm_client: Optional[StructuredLLMClient] = None,
    searcher: Optional[AuthoritativeSourceSearcher] = None,
    prompt_registry: Optional[PromptRegistry] = None,
) -> AdvisorResponse:
    """Produce a helpful conversational advisor reply with optional lightweight search & plan seed."""
    brief_raw = state.get("brief")
    plan_raw = state.get("plan")
    brief: Dict[str, Any] = brief_raw if isinstance(brief_raw, dict) else {}
    plan: Dict[str, Any] = plan_raw if isinstance(plan_raw, dict) else {}
    existing_skus = [
        str(s.get("sku_name") or "").strip()
        for s in (plan.get("candidate_skus") or [])
        if isinstance(s, dict) and str(s.get("sku_name") or "").strip()
    ]
    quick_hits = _quick_search(searcher, decision, existing_skus)

    specs_summary: Dict[str, Dict[str, Any]] = {}
    if db is not None:
        for sku in existing_skus:
            s_data = db.get_specs(sku)
            if s_data:
                specs_summary[sku] = {k: v.get("value") for k, v in s_data.items()}

    wr = state.get("written_report")
    if not isinstance(wr, dict):
        sec = state.get("report_sections")
        wr = sec.get("written_report") if isinstance(sec, dict) else None
    report_summary = ""
    if isinstance(wr, dict):
        report_summary = strip_internal_ref_tokens(
            f"{wr.get('title') or ''}\n{wr.get('introduction') or ''}\n{wr.get('conclusion') or ''}"
        )[:1200]

    context_digest = {
        "brief": brief,
        "candidate_skus": existing_skus,
        "specs_matrix": specs_summary,
        "report_summary": report_summary,
    }

    client = llm_client or StructuredLLMClient()
    registry = prompt_registry or PromptRegistry()
    if client.active_provider is not None:
        try:
            tpl = registry.get("conversation_advisor")
            compact_hist = [
                {"role": m.get("role"), "text": str(m.get("text") or "")[:240]}
                for m in list(chat_history)[-8:]
            ]
            sys_p, usr_p = tpl.render(
                {
                    "user_message": user_message,
                    "has_existing_report": "true" if has_existing_report else "false",
                    "memory_hint": memory_hint or "无",
                    "chat_history_json": json.dumps(compact_hist, ensure_ascii=False),
                    "context_digest_json": json.dumps(context_digest, ensure_ascii=False),
                    "quick_search_hits_json": json.dumps(quick_hits, ensure_ascii=False),
                }
            )
            payload = client.complete_json(
                system_prompt=sys_p,
                user_prompt=usr_p,
                tools=None,
                temperature=0.35,
            )
            reply = strip_internal_ref_tokens(str(payload.get("reply") or "").strip())
            raw_sp = payload.get("suggested_plan")
            suggested_plan: Optional[Dict[str, Any]] = None
            if not has_existing_report and isinstance(raw_sp, dict):
                cands = [
                    str(c).strip()
                    for c in (raw_sp.get("candidate_skus") or [])
                    if str(c).strip()
                ]
                if cands:
                    sc_norm = normalize_scenario(str(raw_sp.get("scenario") or "")) or "new_product_pitch"
                    suggested_plan = {
                        "our_product": str(raw_sp.get("our_product") or "").strip(),
                        "candidate_skus": cands[:4],
                        "scenario": sc_norm,
                        "core_decision": str(raw_sp.get("core_decision") or user_message).strip(),
                    }
            if reply:
                return AdvisorResponse(
                    reply=reply,
                    suggested_plan=suggested_plan,
                    search_hits=quick_hits,
                    reasoning_content=str(payload.get("_reasoning_content") or "").strip(),
                )
        except Exception:
            pass

    # Deterministic friendly fallback
    if _CHITCHAT_RE.match(user_message.strip()):
        return AdvisorResponse(
            reply=(
                "很高兴帮到您！如果需要继续调整报告某章节的写法、深挖某款机型的参数差异，"
                "或者补充新的对比机型，直接告诉我就可以。"
                if has_existing_report
                else "您好！告诉我您想关注的价位段、机型或产品方向，我们可以先一起聊聊行情与对标思路，确定后再由您批准开跑完整调研报告。"
            ),
            suggested_plan=None,
            search_hits=[],
        )

    if has_existing_report:
        lines: List[str] = ["结合当前已收集到的报告数据与资料，先与您同步几点参考："]
        if specs_summary:
            for sku, vals in list(specs_summary.items())[:4]:
                bits = []
                if vals.get("price_cny") is not None:
                    bits.append(f"首发价 {vals['price_cny']} 元")
                if vals.get("battery_mah") is not None:
                    bits.append(f"电池 {vals['battery_mah']} mAh")
                if vals.get("charging_w") is not None:
                    bits.append(f"快充 {vals['charging_w']} W")
                if bits:
                    lines.append(f"- **{sku}**：{'，'.join(bits)}")
        elif quick_hits:
            for h in quick_hits[:2]:
                lines.append(f"- **{h['title']}**：{h['snippet'][:140]}")
        else:
            lines.append("- 目前报告主体结论已归档，如需针对某一条假设深入检索验证或修改某章表述，可以告诉我具体方向。")
        lines.append("\n当前回答仅作交流讨论，**不会改动您的已有报告**；如果您希望把本轮探讨结论写进报告，点击下方「将本轮讨论结论补充进报告」即可。")
        return AdvisorResponse(reply="\n".join(lines), suggested_plan=None, search_hits=quick_hits)

    mentioned = _extract_models(user_message)
    default_cands = list(dict.fromkeys(mentioned + ["Xiaomi 15", "OPPO Find X8", "vivo X200"]))[:3]
    if "3000" in user_message or "2500" in user_message or "轻薄" in user_message:
        default_cands = list(dict.fromkeys(mentioned + ["REDMI K80", "iQOO Neo10", "OPPO Reno13"]))[:3]
    hint_lines = [
        "我们可以先不急着出完整报告，先一起把对标范围和核心问题聊清楚：",
    ]
    if quick_hits:
        hint_lines.append("根据初步检索，目前该方向的主要参考线索包括：")
        for h in quick_hits[:3]:
            hint_lines.append(f"- **{h['title']}**：{h['snippet'][:120]}")
    else:
        hint_lines.append(f"- 目前建议重点纳入比对的热门样本：**{'、'.join(default_cands)}**。")
    hint_lines.append(
        "\n您可以继续告诉我预算、侧重卖点（例如更看重护眼直屏还是轻薄大电池），也可以直接勾选下方推荐对比机型生成正式研究计划。"
    )
    return AdvisorResponse(
        reply="\n".join(hint_lines),
        suggested_plan={
            "our_product": mentioned[0] if mentioned else "",
            "candidate_skus": default_cands,
            "scenario": "new_product_pitch" if ("立项" in user_message or "做个" in user_message) else "feature_launch",
            "core_decision": user_message,
        },
        search_hits=quick_hits,
    )
