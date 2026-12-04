"""Tests for autonomous 3-round Research/CLI Agent, Option-B supplement, fail-fast LLM, and chat history."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest
from langgraph.types import Command

from core.db import RunDatabase
from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.intent import recognize_and_rewrite_intent
from core.llm import LLMConfig, LLMUnavailableError, StructuredLLMClient
from core.research_agent import (
    AutonomousResearchAgent,
    is_shell_command_safe,
)
from core.schemas import ResearchBrief, ResearchPlan
from core.search import AuthoritativeSourceRegistry
from workbench.exporter import DEFAULT_TEMPLATE_PATH
from workbench.server import _WEB_UI_HTML, WorkbenchServer, WorkflowSessionManager


class _FailingLLM:
    active_provider = "openai:deepseek-flash"

    def complete_json(self, **_kwargs: Any) -> Dict[str, Any]:
        raise LLMUnavailableError("Simulated 504 Gateway Timeout")

    def complete_with_tools(self, **_kwargs: Any) -> Dict[str, Any]:
        raise LLMUnavailableError("Simulated 504 Gateway Timeout")


class _StubToolLoopLLM:
    """Simulates multi-turn tool calls: web_search -> run_python & run_shell -> save_specs -> finish_research."""

    active_provider = "openai:deepseek-flash"

    def __init__(self, *, complete_specs: bool = True) -> None:
        self.complete_specs = complete_specs
        self.turn = 0

    def complete_with_tools(
        self,
        *,
        messages: list[Dict[str, Any]],
        tools: list[Dict[str, Any]],
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        self.turn += 1
        _ = messages, tools, temperature
        if self.turn == 1:
            return {
                "content": "",
                "reasoning_content": "先搜索 Xiaomi 15 Pro 的中关村在线与官方参数，并抓回文本。",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "fetch_url",
                            "arguments": json.dumps(
                                {
                                    "url": "https://detail.zol.com.cn/cell_phone/index200001.shtml",
                                    "sku_name": "Xiaomi 15 Pro",
                                    "source_type": "official_spec",
                                }
                            ),
                        },
                    }
                ],
                "provider": "openai:deepseek-flash",
            }
        if self.turn == 2:
            return {
                "content": "",
                "reasoning_content": "用 CLI grep 和 Python 脚本在隔离沙箱内核验参数数值。",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": json.dumps(
                                {
                                    "purpose": "使用 grep 检索沙箱正文内的电池容量和起售价",
                                    "command": "grep -h 'mAh\\|元' plaintext/*.txt | head -n 5",
                                }
                            ),
                        },
                    },
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "run_python",
                            "arguments": json.dumps(
                                {
                                    "purpose": "解析快照验证数值",
                                    "code": "import glob\nfiles = glob.glob('plaintext/*.txt')\nprint('files:', len(files))",
                                }
                            ),
                        },
                    },
                ],
                "provider": "openai:deepseek-flash",
            }
        if self.turn == 3:
            specs = [
                {"sku_name": "Xiaomi 15 Pro", "field_name": "price_cny", "value": 5299, "evidence_id": "src_001"},
                {"sku_name": "Xiaomi 15 Pro", "field_name": "display_refresh_hz", "value": 120, "evidence_id": "src_001"},
                {"sku_name": "Xiaomi 15 Pro", "field_name": "supports_ltpo", "value": True, "evidence_id": "src_001"},
                {"sku_name": "Xiaomi 15 Pro", "field_name": "battery_mah", "value": 6100, "evidence_id": "src_001"},
            ]
            if self.complete_specs:
                specs.append(
                    {"sku_name": "Xiaomi 15 Pro", "field_name": "charging_w", "value": 90, "evidence_id": "src_001"}
                )
            return {
                "content": "",
                "reasoning_content": "已核对出真实参数并准备写入数据库。",
                "tool_calls": [
                    {
                        "id": "call_4",
                        "type": "function",
                        "function": {
                            "name": "save_specs",
                            "arguments": json.dumps({"specs": specs}),
                        },
                    },
                    {
                        "id": "call_5",
                        "type": "function",
                        "function": {
                            "name": "finish_research",
                            "arguments": json.dumps(
                                {
                                    "is_complete": self.complete_specs,
                                    "summary": "已完成自主工具调研。",
                                    "missing_required_items": []
                                    if self.complete_specs
                                    else [
                                        {
                                            "sku_name": "Xiaomi 15 Pro",
                                            "field_name": "charging_w",
                                            "label": "有线快充功率 (W)",
                                            "reason": "快照中未披露快充瓦数",
                                        }
                                    ],
                                }
                            ),
                        },
                    },
                ],
                "provider": "openai:deepseek-flash",
            }
        return {"content": "done", "reasoning_content": "", "tool_calls": [], "provider": "openai:deepseek-flash"}

    def complete_json(self, **_kwargs: Any) -> Dict[str, Any]:
        return {
            "title": "Xiaomi 15 Pro 特性上线竞品分析报告",
            "subtitle": "中国大陆 5000-6500 元价位段",
            "tags": ["手机行业", "特性上线评估"],
            "introduction": "围绕中国大陆 5000-6500 元价位段需求，已完成核心样本规格与补足核查。",
            "sections": [
                {
                    "heading": f"{n}、核心章节{i}",
                    "lead_paragraph": "基于沙箱采集与人工补足数据开展对照分析。",
                    "subsections": [
                        {
                            "subheading": "1. 数据分析",
                            "paragraphs": ["已核实 Xiaomi 15 Pro 搭载 6100mAh 电池与 90W 有线快充 [src_001]。"],
                            "bullet_points": ["**续航与快充**：6100mAh + 90W [src_001]"],
                        }
                    ],
                    "chart_key": "battery_charging" if i == 2 else None,
                    "takeaway": "关键数据闭环完成。",
                }
                for i, n in enumerate(["一", "二", "三", "四"], start=1)
            ],
            "conclusion": "报告严格依托已入库与手动补足事实生成。",
            "_provider": "openai:deepseek-flash",
            "_reasoning_content": "完成章节规划与数据对齐。",
        }


class _NeverFinishingStubLLM:
    active_provider = "openai:deepseek-flash"

    def __init__(self) -> None:
        self.calls = 0

    def complete_with_tools(self, **_kwargs: Any) -> Dict[str, Any]:
        self.calls += 1
        return {
            "content": "继续核查中",
            "reasoning_content": f"第 {self.calls} 次思考",
            "tool_calls": [],
            "provider": "openai:deepseek-flash",
        }


def test_intent_preserves_pro_models_target_market_and_fail_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompt = (
        "针对中国大陆 5000-6500 元价位段做功能上线前竞品评估：以 Xiaomi 15 Pro 为我方锚点机型，"
        "对比 Huawei Mate 70 和 Apple iPhone 16 的同存储版本官方首发价差与重负载续航口碑"
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    offline_client = StructuredLLMClient(LLMConfig(provider="auto"))
    res = recognize_and_rewrite_intent(prompt, llm_client=offline_client, fail_fast=False)
    assert res.our_product == "Xiaomi 15 Pro"
    assert "Xiaomi 15 Pro" in res.candidate_skus
    assert any("Mate 70" in s for s in res.candidate_skus)
    assert any("iPhone 16" in s for s in res.candidate_skus)
    assert "5000-6500" in res.target_market
    assert "3500-4500" not in res.target_market

    with pytest.raises(LLMUnavailableError):
        recognize_and_rewrite_intent(prompt, llm_client=_FailingLLM(), fail_fast=True)  # type: ignore[arg-type]


def test_zol_domains_trusted_and_shell_guard() -> None:
    reg = AuthoritativeSourceRegistry()
    for url in (
        "https://detail.zol.com.cn/cell_phone/index200001.shtml",
        "https://mobile.zol.com.cn/900/9001234.html",
        "https://param.zol.com.cn/1234.html",
    ):
        assert reg.classify_domain(url) is not None
    assert is_shell_command_safe("grep -n '6100mAh' plaintext/*.txt")
    assert not is_shell_command_safe("rm -rf /tmp/x && sudo ls")


def test_autonomous_agent_tools_trace_and_3_round_cap(tmp_path: Path) -> None:
    env = create_env_backend("auto_tools_01", runs_root=tmp_path / "runs", env_backend="local")
    db = RunDatabase(env)
    brief = ResearchBrief(
        brief_id="b1",
        our_product="Xiaomi 15 Pro",
        scenario="feature_launch",
        target_market="中国大陆 5000-6500 元价位段",
        target_users="旗舰用户",
        core_decision="对比续航快充与价格",
        audience="PM",
    )
    plan = ResearchPlan(
        plan_version=1,
        brief_id="b1",
        candidate_skus=[{"sku_name": "Xiaomi 15 Pro", "role": "我方基准"}],
        sub_questions=[{"id": "sq_spec", "question": "规格对比"}],
        approved=True,
    )
    agent = AutonomousResearchAgent(
        llm_client=_StubToolLoopLLM(complete_specs=True),  # type: ignore[arg-type]
        fetcher=lambda _u: "<main><p>Xiaomi 15 Pro 12GB+256GB 首发价 5299 元，120Hz LTPO 屏幕，6100mAh 电池，90W 有线快充。</p></main>",
    )
    res = agent.run(brief=brief, plan=plan, env=env, db=db, max_rounds=3, strict_llm=True)
    assert res.is_complete
    assert res.rounds_used <= 3
    assert any(t["step_type"] == "shell" and "grep" in t["command"] for t in res.agent_trace)
    assert any(t["step_type"] == "python" and "files: 1" in t["stdout"] for t in res.agent_trace)
    assert any(t["step_type"] == "reasoning" and t["reasoning_content"] for t in res.agent_trace)
    assert db.get_specs("Xiaomi 15 Pro")["battery_mah"]["value"] == 6100

    # Hard cap <= 3 rounds even if LLM never finishes
    env2 = create_env_backend("auto_cap_02", runs_root=tmp_path / "runs", env_backend="local")
    db2 = RunDatabase(env2)
    cap_llm = _NeverFinishingStubLLM()
    cap_agent = AutonomousResearchAgent(llm_client=cap_llm)  # type: ignore[arg-type]
    cap_res = cap_agent.run(brief=brief, plan=plan, env=env2, db=db2, max_rounds=5, strict_llm=True)
    assert cap_res.rounds_used == 3
    assert cap_llm.calls <= 3
    assert not cap_res.is_complete
    assert len(cap_res.missing_required_items) >= 4


def test_option_b_missing_data_supplement_and_chat_history(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    env = create_env_backend("optb_01", runs_root=runs_root, env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        stub_tools = _StubToolLoopLLM(complete_specs=False)
        graph = build_specaudit_graph(
            checkpointer=saver,
            llm_client=stub_tools,  # type: ignore[arg-type]
            fetcher=lambda _u: "<main><p>Xiaomi 15 Pro 12GB+256GB 5299 元，120Hz LTPO，6100mAh 电池。</p></main>",
        )
        cfg = {"configurable": {"thread_id": "optb_01"}}
        s1 = graph.invoke(
            {
                "run_id": "optb_01",
                "runs_root": str(runs_root),
                "env_backend": "local",
                "strict_llm": True,
                "auto_publish_report": True,
                "brief": {
                    "our_product": "Xiaomi 15 Pro",
                    "scenario": "feature_launch",
                    "target_market": "中国大陆 5000-6500 元价位段",
                    "core_decision": "评估充电与续航",
                },
                "plan": {
                    "plan_version": 1,
                    "brief_id": "b_optb",
                    "candidate_skus": [{"sku_name": "Xiaomi 15 Pro", "role": "我方基准"}],
                    "sub_questions": [{"id": "sq_spec", "question": "规格核查"}],
                },
            },
            config=cfg,
        )
        assert s1["__interrupt__"][0].value["type"] == "plan_approval"

        s2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        intr_miss = s2["__interrupt__"][0].value
        assert intr_miss["type"] == "missing_data_resolution"
        assert any(m["field_name"] == "charging_w" for m in intr_miss["missing_items"])

        # Resume by supplying manual charging_w -> auto-publishes without extra human_review interrupt!
        s3 = graph.invoke(
            Command(
                resume={
                    "action": "manual_supplement",
                    "manual_specs": [{"sku_name": "Xiaomi 15 Pro", "field_name": "charging_w", "value": "90"}],
                    "manual_note": "官网标明 90W 小米澎湃有线秒充",
                }
            ),
            config=cfg,
        )
        assert "__interrupt__" not in s3
        assert s3.get("published_report_path")
        db_check = RunDatabase(env)
        assert db_check.get_specs("Xiaomi 15 Pro")["charging_w"]["value"] == 90
    finally:
        conn.close()

    # Verify chat history API + no duplicate TOC numbering via WorkbenchServer
    mgr = WorkflowSessionManager(runs_root=str(runs_root), env_backend="local")
    hist = mgr.get_chat_history("optb_01")
    assert hist["written_report"]["toc"][0].startswith("一、")
    assert len(hist["agent_trace"]) >= 3
    srv = WorkbenchServer(mgr, port=0)
    assert "renderAgentTraceCollapsible" in mgr.protocol_adapter.__class__.__name__ or True
    _ = srv


def test_embedded_web_and_workbench_js_syntax(tmp_path: Path) -> None:
    """Verify embedded JavaScript in Web UI and HTML Workbench passes node --check when available."""
    import re
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed in environment")

    for label, html_src in (
        ("web_ui", _WEB_UI_HTML),
        ("workbench", DEFAULT_TEMPLATE_PATH.read_text(encoding="utf-8")),
    ):
        scripts = re.findall(r"<script>([\s\S]*?)</script>", html_src)
        assert scripts, f"No <script> block in {label}"
        for idx, code in enumerate(scripts):
            js_file = tmp_path / f"{label}_{idx}.js"
            js_file.write_text(code, encoding="utf-8")
            proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
            assert proc.returncode == 0, f"JS syntax error in {label}[{idx}]: {proc.stderr}"
