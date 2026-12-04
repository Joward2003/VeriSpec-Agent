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
from core.llm import LLMUnavailableError, StructuredLLMClient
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
        return "lab_test"
    return "lab_test"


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
            "description": "使用权威白名单域名（含官网、中关村在线 detail.zol.com.cn、IT之家等）执行联网搜索，返回标题、URL与正文摘要，并自动留存本地文本快照供分析。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_name": {"type": "string", "description": "目标机型全称，例如 Xiaomi 15 Pro"},
                    "source_type": {"type": "string", "enum": ["spec", "price", "review"], "description": "检索侧重点"},
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "1-3 条精准搜索词（建议包含官网参数页或中关村在线规格对比词）",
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
            "description": "抓取指定白名单 URL 网页正文并写入当前沙箱 snapshots/ 与 plaintext/，返回 evidence_id 与正文前 2000 字。",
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
    ) -> None:
        self.llm_client = llm_client
        self.searcher = searcher or AuthoritativeSourceSearcher(llm_client=llm_client)
        self.fetcher = fetcher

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

        skus = [str(s.get("sku_name") or "").strip() for s in plan.candidate_skus if str(s.get("sku_name") or "").strip()]
        sub_qs = list(plan.sub_questions or [])
        existing_ev = db.list_evidence(exclude_internal=False)
        ev_counter = len(existing_ev)

        trace: List[Dict[str, Any]] = []
        finished_payload: Optional[Dict[str, Any]] = None
        script_seq = 0

        system_prompt = (
            "你是 VeriSpec 自主竞品调研与数据工程专家。你拥有运行在隔离沙箱内的全套检索、网页抓取、Python 编程和 CLI 终端工具权限。\n"
            "【工作原则】\n"
            "1. 严格围绕用户的目标市场、机型清单和核查维度自主规划关键词，分轮检索并核验数据。\n"
            "2. 你可以调用 `web_search` 搜索权威官网、中关村在线（zol.com.cn / detail.zol.com.cn）、IT之家、GSMArena、Notebookcheck 等；必要时用 `fetch_url` 深抓正文。\n"
            "3. 所有抓取的正文都会落盘在当前目录的 `plaintext/*.txt` 与 `snapshots/*.html` 下。请主动使用 `run_shell`（如 grep/ls/wc）与 `run_python` 编写清洗核验脚本来精确抽取同存储版本（如 12GB+256GB / 256GB）官方首发价、120Hz LTPO、电池容量、快充与重负载口碑。\n"
            "4. 找到明确出处并经核实的参数，请立即调用 `save_specs` 入库（必须附带真实存在的 `evidence_id`），绝不编造未在快照中找到的数字。\n"
            "5. 本次任务最多允许 3 轮研究闭环：请持续核查，直到核心机型的关键规格与口碑证据全部集齐，或者在用尽手段确认确实缺失后调用 `finish_research`。"
        )
        user_prompt = (
            f"【调研简报】\n"
            f"- 业务场景: {brief.scenario}\n"
            f"- 我方锚点机型: {brief.our_product}\n"
            f"- 全部对比机型: {', '.join(skus)}\n"
            f"- 目标市场与价位段: {brief.target_market}\n"
            f"- 核心决策问题: {brief.core_decision}\n"
            f"- 确认核查子问题:\n{json.dumps(sub_qs, ensure_ascii=False, indent=2)}\n\n"
            "必须尽可能集齐每款对比机型的核心参数：`price_cny`（同口径官方首发价 CNY）、`ram_gb`、`storage_gb`、`display_refresh_hz`、`supports_ltpo`、`battery_mah`、`charging_w`，以及重负载发热/续航实测口碑。\n"
            "现在开始第 1 轮自主检索与核验。"
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        max_tool_turns = capped_rounds * 5
        logical_round = 1

        for turn_idx in range(1, max_tool_turns + 1):
            t0 = time.monotonic()
            try:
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
                trace.append(
                    {
                        "round": logical_round,
                        "step_type": "reasoning",
                        "title": f"第 {logical_round} 轮 · 模型思考与决策",
                        "reasoning_content": reasoning_txt or assistant_text,
                        "tool_name": "",
                        "tool_args": {},
                        "code": "",
                        "command": "",
                        "stdout": assistant_text if reasoning_txt and assistant_text else "",
                        "stderr": "",
                        "exit_code": 0,
                        "duration_ms": elapsed_ms,
                        "timestamp": _now_iso(),
                    }
                )

            assistant_msg: Dict[str, Any] = {"role": "assistant", "content": assistant_text or None}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if not tool_calls:
                if logical_round >= capped_rounds:
                    break
                logical_round += 1
                missing_now = self._compute_missing_specs(db, skus)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"进入第 {logical_round}/{capped_rounds} 轮：当前仍缺核心参数 {json.dumps(missing_now, ensure_ascii=False)}。"
                            "请继续调用工具补采并入库；若确认集齐或无法获取，请调用 `finish_research`。"
                        ),
                    }
                )
                continue

            should_stop = False
            saw_search_in_turn = False
            for tc in tool_calls:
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
                    "round": logical_round,
                    "step_type": fn_name or "tool",
                    "title": fn_name,
                    "reasoning_content": "",
                    "tool_name": fn_name,
                    "tool_args": args,
                    "code": "",
                    "command": "",
                    "stdout": "",
                    "stderr": "",
                    "exit_code": 0,
                    "duration_ms": 0,
                    "timestamp": _now_iso(),
                }

                if fn_name == "web_search":
                    saw_search_in_turn = True
                    sku = str(args.get("sku_name") or (skus[0] if skus else brief.our_product))
                    stype = str(args.get("source_type") or "spec")
                    queries = [str(q).strip() for q in (args.get("queries") or []) if str(q).strip()]
                    step_entry["title"] = f"联网搜索 · {sku} ({stype})"
                    tool_result, ev_counter = self._exec_web_search(
                        env=env,
                        db=db,
                        sku_name=sku,
                        source_type=stype,
                        queries=queries[:3],
                        ori_question=brief.core_decision,
                        ev_counter=ev_counter,
                    )
                    step_entry["stdout"] = json.dumps(tool_result, ensure_ascii=False, indent=2)

                elif fn_name == "fetch_url":
                    url = str(args.get("url") or "").strip()
                    sku = str(args.get("sku_name") or brief.our_product)
                    stype = _map_source_type(str(args.get("source_type") or "official_spec"))
                    step_entry["title"] = f"抓取网页 · {url[:60]}"
                    tool_result, ev_counter = self._exec_fetch_url(
                        env=env,
                        db=db,
                        url=url,
                        sku_name=sku,
                        source_type=stype,
                        ev_counter=ev_counter,
                    )
                    step_entry["stdout"] = _truncate(str(tool_result.get("preview") or json.dumps(tool_result, ensure_ascii=False)), 2000)

                elif fn_name == "run_python":
                    script_seq += 1
                    purpose = str(args.get("purpose") or f"Python 数据处理 #{script_seq}")
                    code = str(args.get("code") or "")
                    step_entry["step_type"] = "python"
                    step_entry["title"] = f"Python 脚本 · {purpose}"
                    step_entry["code"] = code
                    tool_result = self._exec_python(env, script_seq, code)
                    step_entry["stdout"] = str(tool_result.get("stdout") or "")
                    step_entry["stderr"] = str(tool_result.get("stderr") or "")
                    step_entry["exit_code"] = int(tool_result.get("exit_code") or 0)

                elif fn_name == "run_shell":
                    purpose = str(args.get("purpose") or "CLI 命令行核验")
                    cmd = str(args.get("command") or "")
                    step_entry["step_type"] = "shell"
                    step_entry["title"] = f"CLI 终端 · {purpose}"
                    step_entry["command"] = cmd
                    tool_result = self._exec_shell(env, cmd)
                    step_entry["stdout"] = str(tool_result.get("stdout") or "")
                    step_entry["stderr"] = str(tool_result.get("stderr") or "")
                    step_entry["exit_code"] = int(tool_result.get("exit_code") or 0)

                elif fn_name == "save_specs":
                    specs_in = list(args.get("specs") or [])
                    step_entry["title"] = f"参数入库 · {len(specs_in)} 项"
                    tool_result = self._exec_save_specs(db, specs_in)
                    step_entry["stdout"] = json.dumps(tool_result, ensure_ascii=False)

                elif fn_name == "finish_research":
                    finished_payload = dict(args)
                    step_entry["title"] = "完成研究门禁评估"
                    tool_result = {"acknowledged": True, "summary": str(args.get("summary") or "")}
                    step_entry["stdout"] = json.dumps(finished_payload, ensure_ascii=False, indent=2)
                    should_stop = True

                else:
                    tool_result = {"error": f"未知工具: {fn_name}"}
                    step_entry["exit_code"] = 1
                    step_entry["stderr"] = tool_result["error"]

                step_entry["duration_ms"] = int((time.monotonic() - step_t0) * 1000)
                trace.append(step_entry)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{turn_idx}"),
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

            if should_stop:
                break
            if saw_search_in_turn and logical_round < capped_rounds:
                logical_round += 1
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
    ) -> tuple[Dict[str, Any], int]:
        provider = self.searcher.resolve_provider()
        results_out: List[Dict[str, Any]] = []
        errors: List[str] = []
        mapped_st = _map_source_type(source_type)

        if provider in {"deepseek", "tavily", "serper"}:
            for q in queries:
                try:
                    if provider == "deepseek":
                        hits = self.searcher._search_deepseek(sku_name, source_type, q, ori_question=ori_question)
                    elif provider == "tavily":
                        hits = self.searcher._search_tavily(sku_name, source_type, q)
                    else:
                        hits = self.searcher._search_serper(sku_name, source_type, q)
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
                except Exception as exc:
                    errors.append(f"{q}: {exc}")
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
            "preview": _truncate(plain, 1800),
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
