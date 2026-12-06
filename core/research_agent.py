"""Autonomous multi-round LLM Research & Sandbox CLI/Python Agent (hard cap <= 3 rounds)."""

from __future__ import annotations

import html
import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence
from urllib.parse import urlparse

import httpx

from core.collector import ingest_html_snapshot
from core.db import RunDatabase
from core.env import LocalIsolatedEnv
from core.intent import is_hypothetical_concept_sku
from core.llm import LLMUnavailableError, StructuredLLMClient, llm_stream_context
from core.schemas import ResearchBrief, ResearchPlan
from core.search import AuthoritativeSourceSearcher, extract_domain

MAX_AUTONOMOUS_ROUNDS = 3

CORE_SPEC_LABELS: Dict[str, str] = {
    "price_cny": "同口径官方首发价 (CNY)",
    "display_refresh_hz": "屏幕刷新率 (Hz)",
    "supports_ltpo": "120Hz LTPO 自适应支持",
    "battery_mah": "电池容量 (mAh)",
    "charging_w": "有线快充功率 (W)",
}

_DANGEROUS_SHELL_RE = re.compile(
    r"(?:"
    r"rm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(?:/|~|\$HOME|\.\./)"
    r"|\bsudo\b|\bmkfs\b|\bshutdown\b|\breboot\b|\bhalt\b"
    r"|:\(\)\s*\{|dd\s+if=|>\s*/dev/sd"
    r")",
    re.IGNORECASE,
)

_ALLOWED_SOURCE_TYPES = {"official_spec", "lab_test", "ecommerce_review", "community_post", "internal_doc"}
_SPEC_FIELD_UNITS = {
    "price_cny": "CNY",
    "ram_gb": "GB",
    "storage_gb": "GB",
    "display_refresh_hz": "Hz",
    "supports_ltpo": "bool",
    "battery_mah": "mAh",
    "charging_w": "W",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n...[已截断，总长度 {len(text)} 字符]"


def _map_source_type(raw: str) -> Literal["official_spec", "lab_test", "ecommerce_review", "community_post", "internal_doc"]:
    val = (raw or "").strip().lower()
    if val in _ALLOWED_SOURCE_TYPES:
        return val  # type: ignore[return-value]
    if val in {"spec", "official"}:
        return "official_spec"
    if val in {"price"}:
        return "official_spec"
    if val in {"review"}:
        return "community_post"
    return "lab_test"


def _to_hit_search_type(raw: str) -> Literal["spec", "price", "review"]:
    val = (raw or "").strip().lower()
    if val in {"price"}:
        return "price"
    if val in {"review", "lab_test", "ecommerce_review", "community_post"}:
        return "review"
    return "spec"


def is_shell_command_safe(command: str) -> bool:
    """Reject host-destructive shell commands before sandbox execution."""
    cmd = (command or "").strip()
    if not cmd:
        return False
    return _DANGEROUS_SHELL_RE.search(cmd) is None


RESEARCH_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "使用权威与社区白名单域名（官网、中关村在线、IT之家、驱动之家、酷安、知乎、什么值得买、GSMArena等）执行联网搜索，每轮每款机型最多允许 3 次搜索。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_name": {"type": "string", "description": "目标机型全称，例如 Xiaomi 15 Pro"},
                    "source_type": {
                        "type": "string",
                        "enum": ["official_spec", "lab_test", "ecommerce_review", "community_post", "spec", "price", "review"],
                        "description": "检索侧重点（official_spec=官网参数定价，lab_test=拆解/续航性能实测，ecommerce_review=电商购机评价，community_post=酷安/知乎真实口碑）",
                    },
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "精准搜索词（每款机型每轮最多 3 条；建议拆分为官网参数、拆解实测、用户评价 3 个角度）",
                    },
                },
                "required": ["sku_name", "queries"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "抓取指定白名单 URL 网页正文并写入当前沙箱 snapshots/ 与 plaintext/，返回 evidence_id 与正文前 4000 字。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "sku_name": {"type": "string"},
                    "source_type": {"type": "string", "enum": ["official_spec", "lab_test", "ecommerce_review", "community_post"]},
                },
                "required": ["url", "sku_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "在当前 run 专属隔离沙箱目录内编写并运行 Python 脚本，可用于解析 plaintext/ 下多篇网页正文、做口径换算、统计验证和输出分析 JSON。",
            "parameters": {
                "type": "object",
                "properties": {
                    "purpose": {"type": "string", "description": "一句中文说明该脚本的目的"},
                    "code": {"type": "string", "description": "完整可执行的 Python 代码"},
                },
                "required": ["purpose", "code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "在当前 run 专属沙箱工作目录内执行 CLI 命令行（如 grep/rg/ls/wc/head/cat/python3 核验），用于快速搜索已保存快照中的数字、价格或续航描述。",
            "parameters": {
                "type": "object",
                "properties": {
                    "purpose": {"type": "string", "description": "一句中文说明该 CLI 指令的目的"},
                    "command": {"type": "string", "description": "单条 zsh/shell 命令（仅在沙箱目录内执行）"},
                },
                "required": ["purpose", "command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_specs",
            "description": "将已从真实快照（evidence_id）核实提取的规格参数写入数据库。",
            "parameters": {
                "type": "object",
                "properties": {
                    "specs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sku_name": {"type": "string"},
                                "field_name": {
                                    "type": "string",
                                    "enum": [
                                        "price_cny",
                                        "ram_gb",
                                        "storage_gb",
                                        "display_refresh_hz",
                                        "supports_ltpo",
                                        "battery_mah",
                                        "charging_w",
                                    ],
                                },
                                "value": {"type": ["number", "boolean", "integer"]},
                                "unit": {"type": "string"},
                                "evidence_id": {"type": "string"},
                                "channel": {"type": "string"},
                                "price_type": {"type": "string"},
                            },
                            "required": ["sku_name", "field_name", "value", "evidence_id"],
                        },
                    }
                },
                "required": ["specs"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_research",
            "description": "结束自主检索与取证。只有在核查完毕（全集齐，或已穷尽线索确认缺失项）时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "is_complete": {"type": "boolean", "description": "核心对比机型与必需规格是否已集齐"},
                    "summary": {"type": "string", "description": "调研与核验完成情况简述"},
                    "missing_required_items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sku_name": {"type": "string"},
                                "field_name": {"type": "string"},
                                "label": {"type": "string"},
                                "reason": {"type": "string"},
                            },
                            "required": ["sku_name", "field_name", "reason"],
                        },
                        "description": "若尚未集齐，逐项列出缺失的机型、字段及未抓到的原因",
                    },
                },
                "required": ["is_complete", "summary"],
            },
        },
    },
]


@dataclass
class AutonomousResearchResult:
    """Structured outcome returned by ``AutonomousResearchAgent.run``."""

    rounds_used: int
    is_complete: bool
    summary: str
    missing_required_items: List[Dict[str, str]] = field(default_factory=list)
    agent_trace: List[Dict[str, Any]] = field(default_factory=list)
    collected_specs: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class AutonomousResearchAgent:
    """LLM-driven multi-round search + sandbox CLI/Python research orchestrator."""

    def __init__(
        self,
        *,
        llm_client: StructuredLLMClient,
        searcher: Optional[AuthoritativeSourceSearcher] = None,
        fetcher: Optional[Callable[[str], str]] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.llm_client = llm_client
        self.searcher = searcher or AuthoritativeSourceSearcher(llm_client=llm_client)
        self.fetcher = fetcher
        self.progress_callback = progress_callback

    def _emit_progress(self, phase_text: str, *, trace_item: Optional[Dict[str, Any]] = None) -> None:
        if self.progress_callback is None:
            return
        try:
            payload: Dict[str, Any] = {"phase_text": phase_text}
            if trace_item is not None:
                payload["trace_item"] = trace_item
            self.progress_callback(payload)
        except Exception:
            pass

    def run(
        self,
        *,
        brief: ResearchBrief,
        plan: ResearchPlan,
        env: LocalIsolatedEnv,
        db: RunDatabase,
        max_rounds: int = MAX_AUTONOMOUS_ROUNDS,
        strict_llm: bool = True,
    ) -> AutonomousResearchResult:
        """Execute up to ``min(max_rounds, 3)`` autonomous search + CLI/Python rounds."""
        capped_rounds = max(1, min(int(max_rounds), MAX_AUTONOMOUS_ROUNDS))
        if self.llm_client.active_provider is None:
            raise LLMUnavailableError("未配置可用大模型 API Key，无法运行自主检索与代码核验 Agent。")

        all_skus = [str(s.get("sku_name") or "").strip() for s in plan.candidate_skus if str(s.get("sku_name") or "").strip()]
        filtered_skus = [
            s
            for s in all_skus
            if not is_hypothetical_concept_sku(
                s,
                scenario=brief.scenario,
                our_product=brief.our_product,
                context_text=f"{brief.our_product} {brief.core_decision}",
            )
        ]
        skus = filtered_skus if filtered_skus else all_skus
        sub_qs = list(plan.sub_questions or [])
        existing_ev = db.list_evidence(exclude_internal=False)
        ev_counter = len(existing_ev)

        trace: List[Dict[str, Any]] = []
        finished_payload: Optional[Dict[str, Any]] = None
        script_seq = 0

        existing_specs_digest = {
            s: {k: v.get("value") for k, v in db.get_specs(s).items() if v.get("value") is not None}
            for s in skus
        }
        existing_nonempty = {s: d for s, d in existing_specs_digest.items() if d}
        if skus and existing_ev and not self._compute_missing_specs(db, skus):
            cache_trace: Dict[str, Any] = {
                "step_id": "reuse_cached_specs",
                "round": 1,
                "step_type": "finish_research",
                "status": "success",
                "title": "复用当前会话已采集的竞品规格与证据库",
                "reasoning_content": "",
                "tool_name": "finish_research",
                "tool_args": {"reused_skus": skus, "evidence_count": len(existing_ev)},
                "code": "",
                "command": "$ check_db_cache --hit",
                "terminal_log": f"当前会话数据库已包含 {len(skus)} 款对标机型的完整核心参数与 {len(existing_ev)} 份网页快照，无需重复联网搜索。",
                "stdout": "cache_hit",
                "stderr": "",
                "exit_code": 0,
                "duration_ms": 0,
                "timestamp": _now_iso(),
            }
            trace.append(cache_trace)
            self._emit_progress(str(cache_trace["title"]), trace_item=cache_trace)
            env.write_text("exports/agent_trace.json", json.dumps(trace, ensure_ascii=False, indent=2))
            return AutonomousResearchResult(
                rounds_used=1,
                is_complete=True,
                summary="已复用当前会话完整竞品数据。",
                missing_required_items=[],
                agent_trace=trace,
                collected_specs={s: db.get_specs(s) for s in skus},
            )

        system_prompt = (
            "你是 VeriSpec 自主竞品调研与数据工程专家。你拥有运行在隔离沙箱内的全套检索、网页抓取、Python 编程和 CLI 终端工具权限。\n"
            "【工作原则】\n"
            "1. 严格围绕用户的目标市场、机型清单和核查维度，结合具体场景自主撰写搜索关键词，分轮检索并核验数据。\n"
            "2. 对不同机型要灵活切换检索角度：official_spec 查官网/中关村在线首发价与基础规格；lab_test 查极客湾/IT之家/驱动之家续航实测与拆解（例如苹果官网不写 mAh 时，专门搜索 iPhone 16 拆解 电池容量 mAh）；ecommerce_review 与 community_post 查酷安、知乎、什么值得买、京东用户的真实好评与差评吐槽。\n"
            "3. 轮次配额上限：共允许 3 轮研究闭环，每轮每款机型最多允许调用 3 次搜索词（例如 3 款机型每轮合计最多 9 次）。请勿对同一款机型重复无效检索，搜到入口 URL 后优先用 `fetch_url` 抓取完整正文并用 `run_python`/`run_shell` 提取参数与口碑。\n"
            "4. 所有抓取正文均保存于 `plaintext/*.txt` 与 `snapshots/*.html`。找到明确出处并经核实的参数，立即调用 `save_specs` 入库（附真实 `evidence_id`），绝不编造未在快照中出现的数字。\n"
            "5. 核心机型关键规格与用户真实口碑集齐，或确认公开信源确实未披露后，调用 `finish_research` 结束。\n"
            "6. 【思维链语言规范】所有内部思考与推演过程（reasoning_content / thinking）必须全程使用自然流畅的简体中文，严禁使用英文思考。"
        )
        our_is_concept = is_hypothetical_concept_sku(
            brief.our_product,
            scenario=brief.scenario,
            our_product=brief.our_product,
            context_text=brief.core_decision,
        )
        anchor_line = (
            f"- 待定义目标新品: {brief.our_product}（尚未定参的拟立项新机，请勿联网搜索该名称，也无需录入其规格；仅检索下方已上市对标竞品以供后续反推新品参数）"
            if our_is_concept
            else f"- 我方锚点机型: {brief.our_product}"
        )
        cached_block = (
            f"\n【当前会话已入库参数（已核实字段无需重复搜索，仅补齐缺失字段与用户口碑即可）】\n{json.dumps(existing_nonempty, ensure_ascii=False, indent=2)}\n"
            if existing_nonempty
            else ""
        )
        user_prompt = (
            f"【调研简报】\n"
            f"- 业务场景: {brief.scenario}\n"
            f"{anchor_line}\n"
            f"- 全部对比机型: {', '.join(skus)}\n"
            f"- 目标市场与价位段: {brief.target_market}\n"
            f"- 核心决策问题: {brief.core_decision}\n"
            f"- 确认核查子问题:\n{json.dumps(sub_qs, ensure_ascii=False, indent=2)}\n"
            f"{cached_block}\n"
            "必须尽可能集齐每款对比机型的核心参数：`price_cny`（同口径官方首发价 CNY）、`ram_gb`、`storage_gb`、`display_refresh_hz`、`supports_ltpo`、`battery_mah`、`charging_w`，以及真实用户评价口碑（发热、续航、屏幕护眼、槽点反馈）。\n"
            f"现在开始第 1 轮自主检索与核验（每款机型本轮上限 3 次检索，共 {max(1, len(skus)) * 3} 次检索额度）。"
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        max_tool_turns = capped_rounds * 6
        logical_round = 1
        per_sku_round_searches: Dict[str, int] = {}
        max_searches_per_sku_round = 3
        max_total_searches_round = max(3, len(skus) * max_searches_per_sku_round)
        total_searches_this_round = 0

        self._emit_progress(f"正在规划第 {logical_round}/{capped_rounds} 轮检索策略与搜索关键词…")

        for turn_idx in range(1, max_tool_turns + 1):
            t0 = time.monotonic()
            cot_step_id = f"r{logical_round}_t{turn_idx}_cot"

            def _on_tool_llm_delta(
                delta: Dict[str, Any],
                cot_step_id: str = cot_step_id,
                logical_round: int = logical_round,
                t0: float = t0,
            ) -> None:
                r_live = str(delta.get("reasoning_content") or "").strip()
                t_names = [str(n).strip() for n in (delta.get("tool_names") or []) if str(n).strip()]
                if r_live:
                    live_entry = {
                        "step_id": cot_step_id,
                        "round": logical_round,
                        "step_type": "reasoning",
                        "status": "running",
                        "title": f"第 {logical_round} 轮 · 思考与检索决策",
                        "reasoning_content": r_live,
                        "tool_name": "",
                        "tool_args": {},
                        "code": "",
                        "command": "",
                        "stdout": "",
                        "stderr": "",
                        "exit_code": None,
                        "duration_ms": int((time.monotonic() - t0) * 1000),
                        "timestamp": _now_iso(),
                    }
                    self._emit_progress(
                        (
                            f"第 {logical_round}/{capped_rounds} 轮 · 正在准备执行 {', '.join(t_names)}…"
                            if t_names
                            else f"第 {logical_round}/{capped_rounds} 轮 · AI 正在思考检索策略…"
                        ),
                        trace_item=live_entry,
                    )
                elif t_names:
                    self._emit_progress(
                        f"第 {logical_round}/{capped_rounds} 轮 · 正在准备执行 {', '.join(t_names)}…"
                    )

            try:
                if self.progress_callback is not None:
                    with llm_stream_context(_on_tool_llm_delta):
                        resp = self.llm_client.complete_with_tools(
                            messages=messages,
                            tools=RESEARCH_TOOLS,
                            temperature=0.15,
                        )
                else:
                    resp = self.llm_client.complete_with_tools(
                        messages=messages,
                        tools=RESEARCH_TOOLS,
                        temperature=0.15,
                    )
            except Exception as exc:
                if strict_llm:
                    raise LLMUnavailableError(f"第 {logical_round} 轮自主检索大模型调用失败：{exc}") from exc
                break

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            reasoning_txt = str(resp.get("reasoning_content") or "").strip()
            assistant_text = str(resp.get("content") or "").strip()
            tool_calls = list(resp.get("tool_calls") or [])

            if reasoning_txt or (assistant_text and not tool_calls):
                r_entry = {
                    "step_id": cot_step_id,
                    "round": logical_round,
                    "step_type": "reasoning",
                    "status": "success",
                    "title": f"第 {logical_round} 轮 · 思考与检索决策",
                    "reasoning_content": reasoning_txt or assistant_text,
                    "tool_name": "",
                    "tool_args": {},
                    "code": "",
                    "command": "",
                    "stdout": "",
                    "stderr": "",
                    "exit_code": 0,
                    "duration_ms": elapsed_ms,
                    "timestamp": _now_iso(),
                }
                trace.append(r_entry)
                self._emit_progress(
                    f"第 {logical_round}/{capped_rounds} 轮 · 思考与工具规划完成",
                    trace_item=r_entry,
                )

            assistant_msg: Dict[str, Any] = {"role": "assistant", "content": assistant_text or None}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if not tool_calls:
                if logical_round >= capped_rounds:
                    break
                logical_round += 1
                per_sku_round_searches.clear()
                total_searches_this_round = 0
                missing_now = self._compute_missing_specs(db, skus)
                self._emit_progress(f"正在开启第 {logical_round}/{capped_rounds} 轮补采检索…")
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"进入第 {logical_round}/{capped_rounds} 轮（本轮搜索配额已重置，每款机型最多 3 次）：当前仍缺核心参数 {json.dumps(missing_now, ensure_ascii=False)}。"
                            "请针对缺失字段更换关键词、结合用户评价搜索或深抓参数页后入库；若确认集齐或无法获取，请调用 `finish_research`。"
                        ),
                    }
                )
                continue

            should_stop = False
            saw_search_in_turn = False
            for tc_idx, tc in enumerate(tool_calls):
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    args = {}

                step_t0 = time.monotonic()
                tool_result: Dict[str, Any]
                step_entry: Dict[str, Any] = {
                    "step_id": f"r{logical_round}_t{turn_idx}_tool_{tc_idx}",
                    "round": logical_round,
                    "step_type": fn_name or "tool",
                    "status": "running",
                    "title": fn_name,
                    "reasoning_content": "",
                    "tool_name": fn_name,
                    "tool_args": args,
                    "code": "",
                    "command": "",
                    "terminal_log": "",
                    "stdout": "",
                    "stderr": "",
                    "exit_code": None,
                    "duration_ms": 0,
                    "timestamp": _now_iso(),
                }

                if fn_name == "web_search":
                    saw_search_in_turn = True
                    sku = str(args.get("sku_name") or (skus[0] if skus else brief.our_product))
                    stype = str(args.get("source_type") or "official_spec")
                    queries = [str(q).strip() for q in (args.get("queries") or []) if str(q).strip()]
                    sku_key = sku.lower()
                    used_sku = per_sku_round_searches.get(sku_key, 0)
                    rem_sku = max(0, max_searches_per_sku_round - used_sku)
                    rem_total = max(0, max_total_searches_round - total_searches_this_round)
                    allowed_n = min(len(queries), rem_sku, rem_total)
                    q_preview = queries[:allowed_n] if allowed_n > 0 else queries
                    step_entry["title"] = f"联网搜索 · {sku} ({stype})"
                    step_entry["command"] = (
                        "\n".join(
                            f'$ search --sku "{sku}" --type {stype} "{q}"'
                            for q in q_preview
                        )
                        or f'$ search --sku "{sku}" --type {stype}'
                    )
                    log_lines: List[str] = ["正在连接权威信源检索接口…"]
                    step_entry["terminal_log"] = "\n".join(log_lines)
                    self._emit_progress(
                        f"正在检索「{sku}」的权威参数与口碑信息（第 {logical_round}/{capped_rounds} 轮）…",
                        trace_item=dict(step_entry),
                    )
                    if allowed_n <= 0:
                        quota_err = (
                            f"「{sku}」在本轮（第 {logical_round} 轮）已达到单机型 3 次搜索上限（本轮总搜索 {total_searches_this_round}/{max_total_searches_round}），"
                            "请优先调用 fetch_url/run_python 处理已抓到的链接或保存规格，勿重复搜索。"
                        )
                        tool_result = {
                            "provider": self.searcher.resolve_provider() or "none",
                            "hits_count": 0,
                            "hits": [],
                            "quota_reached": True,
                            "errors": [quota_err],
                        }
                        log_lines.append(f"[WARN] 配额上限：{quota_err}")
                    else:
                        exec_queries = queries[:allowed_n]
                        per_sku_round_searches[sku_key] = used_sku + len(exec_queries)
                        total_searches_this_round += len(exec_queries)

                        def _on_search_log(
                            line_msg: str,
                            phase_hint: str,
                            _lines: List[str] = log_lines,
                            _entry: Dict[str, Any] = step_entry,
                            _t0: float = step_t0,
                        ) -> None:
                            _lines.append(line_msg)
                            _entry["terminal_log"] = "\n".join(_lines)
                            _entry["duration_ms"] = int((time.monotonic() - _t0) * 1000)
                            self._emit_progress(phase_hint, trace_item=dict(_entry))

                        tool_result, ev_counter = self._exec_web_search(
                            env=env,
                            db=db,
                            sku_name=sku,
                            source_type=stype,
                            queries=exec_queries,
                            ori_question=brief.core_decision,
                            ev_counter=ev_counter,
                            on_progress_log=_on_search_log,
                        )
                    has_err = bool(tool_result.get("quota_reached")) or (
                        bool(tool_result.get("errors")) and int(tool_result.get("hits_count") or 0) == 0
                    )
                    err_list = [str(e) for e in (tool_result.get("errors") or []) if str(e).strip()]
                    if err_list and not tool_result.get("quota_reached"):
                        log_lines.append(f"[ERROR] {'；'.join(err_list)}")
                    log_lines.append(
                        f"[SUMMARY] 检索完成 · 累计入库命中 {int(tool_result.get('hits_count') or 0)} 条"
                    )
                    step_entry["stdout"] = json.dumps(tool_result, ensure_ascii=False, indent=2)
                    step_entry["terminal_log"] = "\n".join(log_lines)
                    step_entry["stderr"] = "\n".join(err_list)
                    step_entry["exit_code"] = 1 if has_err else 0
                    step_entry["status"] = "error" if has_err else "success"

                elif fn_name == "fetch_url":
                    url = str(args.get("url") or "").strip()
                    sku = str(args.get("sku_name") or brief.our_product)
                    stype = _map_source_type(str(args.get("source_type") or "official_spec"))
                    step_entry["title"] = f"抓取网页 · {url[:60]}"
                    step_entry["command"] = f'$ fetch "{url}" --sku "{sku}" --type {stype}'
                    step_entry["terminal_log"] = f"正在请求 {url} 并清洗 HTML 正文…"
                    self._emit_progress(
                        f"正在抓取网页详情（{extract_domain(url) or sku}）…",
                        trace_item=dict(step_entry),
                    )
                    tool_result, ev_counter = self._exec_fetch_url(
                        env=env,
                        db=db,
                        url=url,
                        sku_name=sku,
                        source_type=stype,
                        ev_counter=ev_counter,
                    )
                    step_entry["stdout"] = _truncate(
                        str(tool_result.get("preview") or json.dumps(tool_result, ensure_ascii=False)),
                        4200,
                    )
                    if not tool_result.get("ok"):
                        err_msg = str(tool_result.get("error") or "网页抓取失败或正文为空")
                        step_entry["exit_code"] = 1
                        step_entry["status"] = "error"
                        step_entry["stderr"] = err_msg
                        step_entry["terminal_log"] = f"[FAILED] {err_msg}"
                    else:
                        step_entry["exit_code"] = 0
                        step_entry["status"] = "success"
                        step_entry["terminal_log"] = (
                            f"[200 OK] 已保存快照 -> {tool_result.get('plain_text_path')} "
                            f"({tool_result.get('evidence_id')})\n\n{step_entry['stdout']}"
                        )

                elif fn_name == "run_python":
                    script_seq += 1
                    purpose = str(args.get("purpose") or f"Python 数据处理 #{script_seq}")
                    code = str(args.get("code") or "")
                    step_entry["step_type"] = "python"
                    step_entry["title"] = f"Python 脚本 · {purpose}"
                    step_entry["command"] = f"$ python3 worksheets/_agent_step_{script_seq}.py"
                    step_entry["code"] = code
                    step_entry["stdout"] = ""
                    step_entry["terminal_log"] = "正在隔离沙箱中执行 Python 脚本…"
                    self._emit_progress(
                        f"正在运行数据处理与参数提取脚本：{purpose}…",
                        trace_item=dict(step_entry),
                    )
                    tool_result = self._exec_python(env, script_seq, code)
                    exit_code = int(tool_result.get("exit_code") or 0)
                    step_entry["stdout"] = str(tool_result.get("stdout") or "")
                    step_entry["stderr"] = str(tool_result.get("stderr") or "")
                    step_entry["terminal_log"] = ""
                    step_entry["exit_code"] = exit_code
                    step_entry["status"] = "success" if exit_code == 0 else "error"

                elif fn_name == "run_shell":
                    purpose = str(args.get("purpose") or "CLI 命令行核验")
                    cmd = str(args.get("command") or "")
                    step_entry["step_type"] = "shell"
                    step_entry["title"] = f"CLI 终端 · {purpose}"
                    step_entry["command"] = f"$ {cmd}" if cmd else "$ (empty)"
                    step_entry["stdout"] = ""
                    step_entry["terminal_log"] = "正在隔离工作目录执行终端指令…"
                    self._emit_progress(
                        f"正在核对已采集的本地网页文本：{purpose}…",
                        trace_item=dict(step_entry),
                    )
                    tool_result = self._exec_shell(env, cmd)
                    exit_code = int(tool_result.get("exit_code") or 0)
                    step_entry["stdout"] = str(tool_result.get("stdout") or "")
                    step_entry["stderr"] = str(tool_result.get("stderr") or "")
                    step_entry["terminal_log"] = ""
                    step_entry["exit_code"] = exit_code
                    step_entry["status"] = "success" if exit_code == 0 else "error"

                elif fn_name == "save_specs":
                    specs_in = list(args.get("specs") or [])
                    step_entry["step_type"] = "save_specs"
                    step_entry["title"] = f"参数入库 · {len(specs_in)} 项"
                    step_entry["command"] = "\n".join(
                        f"UPSERT sku_specs ({it.get('sku_name')}) {it.get('field_name')} = {it.get('value')} [{it.get('evidence_id')}]"
                        for it in specs_in[:15]
                        if isinstance(it, dict)
                    ) or "$ save_specs (0 items)"
                    step_entry["terminal_log"] = f"正在校验并写入 {len(specs_in)} 项实证规格参数…"
                    self._emit_progress(
                        f"正在校验并入库 {len(specs_in)} 项实证规格参数…",
                        trace_item=dict(step_entry),
                    )
                    tool_result = self._exec_save_specs(db, specs_in)
                    saved_n = int(tool_result.get("saved") or 0)
                    rej = [str(r) for r in (tool_result.get("rejected") or []) if str(r).strip()]
                    exit_code = 1 if (saved_n == 0 and rej) else 0
                    step_entry["stdout"] = json.dumps(tool_result, ensure_ascii=False)
                    step_entry["stderr"] = "\n".join(rej)
                    step_entry["exit_code"] = exit_code
                    step_entry["status"] = "error" if exit_code != 0 else "success"
                    step_entry["terminal_log"] = (
                        f"成功写入 SQLite 规格库: {saved_n} 项"
                        + (f"\n拦截项 ({len(rej)}): " + "；".join(rej) if rej else "")
                    )

                elif fn_name == "finish_research":
                    finished_payload = dict(args)
                    step_entry["title"] = "完成研究门禁评估"
                    step_entry["command"] = "$ finish_research --verify-completeness"
                    tool_result = {"acknowledged": True, "summary": str(args.get("summary") or "")}
                    step_entry["stdout"] = json.dumps(finished_payload, ensure_ascii=False, indent=2)
                    step_entry["terminal_log"] = str(args.get("summary") or "已完成多轮检索与规格完整性盘点。")
                    step_entry["exit_code"] = 0
                    step_entry["status"] = "success"
                    self._emit_progress("已完成证据与规格盘点，准备进入对比计算阶段…", trace_item=dict(step_entry))
                    should_stop = True

                else:
                    tool_result = {"error": f"未知工具: {fn_name}"}
                    step_entry["exit_code"] = 1
                    step_entry["status"] = "error"
                    step_entry["stderr"] = tool_result["error"]
                    step_entry["terminal_log"] = f"[ERROR] {tool_result['error']}"

                step_entry["duration_ms"] = int((time.monotonic() - step_t0) * 1000)
                trace.append(step_entry)
                self._emit_progress(step_entry["title"], trace_item=step_entry)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{turn_idx}"),
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

            if should_stop:
                break
            if saw_search_in_turn and logical_round < capped_rounds and total_searches_this_round >= max_total_searches_round:
                logical_round += 1
                per_sku_round_searches.clear()
                total_searches_this_round = 0
            elif turn_idx >= max_tool_turns - 1:
                break

        # Final deterministic completeness check across all candidate SKUs
        det_missing = self._compute_missing_specs(db, skus)
        llm_missing = list((finished_payload or {}).get("missing_required_items") or [])
        merged_missing: List[Dict[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        for item in det_missing + llm_missing:
            sku_k = str(item.get("sku_name") or "").strip()
            fld_k = str(item.get("field_name") or "").strip()
            if not sku_k or not fld_k or (sku_k, fld_k) in seen_keys:
                continue
            seen_keys.add((sku_k, fld_k))
            merged_missing.append(
                {
                    "sku_name": sku_k,
                    "field_name": fld_k,
                    "label": str(item.get("label") or CORE_SPEC_LABELS.get(fld_k, fld_k)),
                    "reason": str(item.get("reason") or f"经 {logical_round} 轮权威检索与核验，公开信源仍未明确披露该规格。"),
                }
            )

        collected_specs = {sku: db.get_specs(sku) for sku in skus}
        is_complete = len(merged_missing) == 0
        summary = str(
            (finished_payload or {}).get("summary")
            or (
                f"已完成 {logical_round} 轮自主检索与代码核验，核心参数全部就绪。"
                if is_complete
                else f"已执行 {logical_round}/{capped_rounds} 轮检索上限，仍有 {len(merged_missing)} 项核心对比参数缺失。"
            )
        )
        env.write_text("exports/agent_trace.json", json.dumps(trace, ensure_ascii=False, indent=2))
        return AutonomousResearchResult(
            rounds_used=logical_round,
            is_complete=is_complete,
            summary=summary,
            missing_required_items=merged_missing,
            agent_trace=trace,
            collected_specs=collected_specs,
        )

    def _compute_missing_specs(self, db: RunDatabase, skus: Sequence[str]) -> List[Dict[str, str]]:
        missing: List[Dict[str, str]] = []
        for sku in skus:
            specs = db.get_specs(sku)
            for field_name, label in CORE_SPEC_LABELS.items():
                val = (specs.get(field_name) or {}).get("value")
                if val is None or val == "":
                    missing.append(
                        {
                            "sku_name": sku,
                            "field_name": field_name,
                            "label": label,
                            "reason": f"{sku} 尚未入库经核实的「{label}」",
                        }
                    )
        return missing

    def _exec_web_search(
        self,
        *,
        env: LocalIsolatedEnv,
        db: RunDatabase,
        sku_name: str,
        source_type: str,
        queries: Sequence[str],
        ori_question: str,
        ev_counter: int,
        on_progress_log: Optional[Callable[[str, str], None]] = None,
    ) -> tuple[Dict[str, Any], int]:
        provider = self.searcher.resolve_provider()
        results_out: List[Dict[str, Any]] = []
        errors: List[str] = []
        mapped_st = _map_source_type(source_type)
        search_st = _to_hit_search_type(source_type)
        total_q = len(queries)

        if provider in {"deepseek", "tavily", "serper"}:
            for q_idx, q in enumerate(queries, start=1):
                if on_progress_log is not None:
                    on_progress_log(
                        f"[{q_idx}/{total_q}] 正在检索: {q}",
                        f"正在检索「{sku_name}」第 {q_idx}/{total_q} 组关键词…",
                    )
                try:
                    if provider == "deepseek":
                        hits = self.searcher._search_deepseek(sku_name, search_st, q, ori_question=ori_question)
                    elif provider == "tavily":
                        hits = self.searcher._search_tavily(sku_name, search_st, q)
                    else:
                        hits = self.searcher._search_serper(sku_name, search_st, q)
                    q_lines: List[str] = []
                    for h in hits[:4]:
                        body = h.snapshot_text or h.snippet or ""
                        ev_id = ""
                        if body.strip():
                            ev_counter += 1
                            ev_id = f"src_{ev_counter:03d}"
                            safe_paras = "</p><p>".join(html.escape(ln) for ln in body.splitlines() if ln.strip())
                            raw_html = f"<article><h1>{html.escape(h.title)}</h1><p>{safe_paras}</p></article>"
                            ingest_html_snapshot(
                                env,
                                db,
                                evidence_id=ev_id,
                                raw_html=raw_html,
                                source_type=mapped_st,
                                sku_name=sku_name,
                                original_url=h.url,
                                sensitivity="public",
                                channel=h.channel,
                                published_at=h.published_at or None,
                            )
                        results_out.append(
                            {
                                "evidence_id": ev_id,
                                "title": h.title,
                                "url": h.url,
                                "domain": h.domain,
                                "published_at": h.published_at,
                                "snippet": _truncate(body, 600),
                            }
                        )
                        tag = ev_id or "no_text"
                        q_lines.append(f"  · [{tag}] {h.domain or 'web'} · {h.title[:48]}")
                    if on_progress_log is not None:
                        summary_msg = f'[OK] "{q}" -> 命中 {len(hits[:4])} 条'
                        if q_lines:
                            summary_msg += "\n" + "\n".join(q_lines)
                        on_progress_log(
                            summary_msg,
                            f"「{sku_name}」第 {q_idx}/{total_q} 组关键词命中 {len(hits[:4])} 条线索",
                        )
                except Exception as exc:
                    err_s = f"{q}: {exc}"
                    errors.append(err_s)
                    if on_progress_log is not None:
                        on_progress_log(
                            f'[ERR] "{q}": {exc}',
                            f"「{sku_name}」检索异常：{exc}",
                        )
        else:
            errors.append("未配置可用联网检索 API Key（DEEPSEEK_API_KEY / TAVILY_API_KEY / SERPER_API_KEY）")

        return {
            "provider": provider or "none",
            "hits_count": len(results_out),
            "hits": results_out[:8],
            "errors": errors,
        }, ev_counter

    def _exec_fetch_url(
        self,
        *,
        env: LocalIsolatedEnv,
        db: RunDatabase,
        url: str,
        sku_name: str,
        source_type: Literal["official_spec", "lab_test", "ecommerce_review", "community_post", "internal_doc"],
        ev_counter: int,
    ) -> tuple[Dict[str, Any], int]:
        classified = self.searcher.registry.classify_domain(url)
        if not classified:
            return {"ok": False, "error": f"URL 未在可信白名单域名内: {extract_domain(url) or url}"}, ev_counter
        try:
            if self.fetcher is not None:
                raw_html = self.fetcher(url)
            else:
                headers = {
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36"
                }
                with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                    resp = client.get(url, headers=headers)
                    resp.raise_for_status()
                    raw_html = resp.text
        except Exception as exc:
            return {"ok": False, "error": f"抓取失败 ({type(exc).__name__}): {exc}"}, ev_counter

        ev_counter += 1
        ev_id = f"src_{ev_counter:03d}"
        rec, _ = ingest_html_snapshot(
            env,
            db,
            evidence_id=ev_id,
            raw_html=raw_html,
            source_type=source_type,
            sku_name=sku_name,
            original_url=url,
            sensitivity="public",
            channel=urlparse(url).netloc or "web",
        )
        plain = ""
        try:
            plain = env.read_text(rec.plain_text_path)
        except FileNotFoundError:
            plain = ""
        return {
            "ok": bool(plain.strip()),
            "evidence_id": ev_id,
            "plain_text_path": rec.plain_text_path,
            "preview": _truncate(plain, 4000),
        }, ev_counter

    def _exec_python(self, env: LocalIsolatedEnv, seq: int, code: str) -> Dict[str, Any]:
        rel_path = f"worksheets/_agent_step_{seq}.py"
        env.write_text(rel_path, code)
        try:
            proc = env.run_isolated_python(rel_path, timeout_seconds=15)
            return {
                "script_path": rel_path,
                "exit_code": proc.returncode,
                "stdout": _truncate(proc.stdout or "", 4000),
                "stderr": _truncate(proc.stderr or "", 2000),
            }
        except Exception as exc:
            return {
                "script_path": rel_path,
                "exit_code": 1,
                "stdout": "",
                "stderr": f"Python 沙箱执行异常: {exc}",
            }

    def _exec_shell(self, env: LocalIsolatedEnv, command: str) -> Dict[str, Any]:
        if not is_shell_command_safe(command):
            return {
                "exit_code": 126,
                "stdout": "",
                "stderr": "安全策略拦截：检测到潜在宿主破坏性 CLI 指令，仅允许在当前沙箱目录内运行检索/核验命令。",
            }
        try:
            proc = subprocess.run(
                ["/bin/zsh", "-c", command],
                cwd=str(env.workspace_root),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            return {
                "exit_code": proc.returncode,
                "stdout": _truncate(proc.stdout or "", 4000),
                "stderr": _truncate(proc.stderr or "", 2000),
            }
        except subprocess.TimeoutExpired:
            return {
                "exit_code": 124,
                "stdout": "",
                "stderr": "CLI 命令执行超时（上限 15 秒）",
            }
        except Exception as exc:
            return {
                "exit_code": 1,
                "stdout": "",
                "stderr": f"CLI 命令执行失败: {exc}",
            }

    def _exec_save_specs(self, db: RunDatabase, specs: Sequence[Any]) -> Dict[str, Any]:
        saved = 0
        rejected: List[str] = []
        for item in specs:
            if not isinstance(item, dict):
                continue
            sku = str(item.get("sku_name") or "").strip()
            field_name = str(item.get("field_name") or "").strip()
            ev_id = str(item.get("evidence_id") or "").strip()
            value = item.get("value")
            if not sku or field_name not in _SPEC_FIELD_UNITS or value is None or not ev_id:
                rejected.append(f"{sku}.{field_name}: 参数不完整")
                continue
            if db.get_evidence(ev_id) is None:
                rejected.append(f"{sku}.{field_name}: 无效 evidence_id '{ev_id}'")
                continue
            unit = str(item.get("unit") or _SPEC_FIELD_UNITS[field_name])
            conds = {
                "channel": str(item.get("channel") or "official"),
                "price_type": str(item.get("price_type") or "launch"),
            }
            db.save_spec(sku, field_name, value, unit, ev_id, conds)
            saved += 1
        return {"saved": saved, "rejected": rejected}
