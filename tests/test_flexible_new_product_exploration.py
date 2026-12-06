"""Tests for flexible new-product parameter exploration, concept SKU handling, and mid-flow chat recovery."""

from __future__ import annotations

import json
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import Mock, patch

import httpx
from langgraph.types import Command

from core.collector import ingest_html_snapshot
from core.db import RunDatabase
from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.intent import is_hypothetical_concept_sku
from core.llm import LLMConfig, StructuredLLMClient
from core.schemas import AuthoritativeSourceHit
from core.search import AuthoritativeSourceSearcher
from workbench.server import WorkbenchServer, WorkflowSessionManager


def _make_mock_http_client(srv: WorkbenchServer) -> httpx.Client:
    with patch("workbench.server.ThreadingHTTPServer", autospec=True) as server_factory:
        server = server_factory.return_value
        server.server_address = ("workbench.test", 8765)
        host, port = srv.start(background=False)
        handler = server_factory.call_args.args[1]

    def handle(request: httpx.Request) -> httpx.Response:
        headers = b"".join(key + b": " + value + b"\r\n" for key, value in request.headers.raw)
        inbound = (
            request.method.encode()
            + b" "
            + request.url.raw_path
            + b" HTTP/1.0\r\n"
            + headers
            + b"\r\n"
            + request.read()
        )
        wire = BytesIO()
        client_socket = Mock()
        client_socket.makefile.return_value = BytesIO(inbound)
        client_socket.sendall.side_effect = wire.write
        handler(client_socket, ("127.0.0.1", 12345), server)
        wire.seek(0)
        response_socket = Mock()
        response_socket.makefile.return_value = wire
        with HTTPResponse(response_socket) as response:
            response.begin()
            return httpx.Response(response.status, headers=response.getheaders(), content=response.read())

    return httpx.Client(base_url=f"http://{host}:{port}", transport=httpx.MockTransport(handle))


def test_is_hypothetical_concept_sku_classification() -> None:
    """Hypothetical/concept codenames are excluded while commercial models stay included."""
    assert is_hypothetical_concept_sku("Nova-Air", scenario="new_product_pitch", our_product="Nova-Air")
    assert is_hypothetical_concept_sku("Nova-Air（暂定名，2500-3500元中端新机）")
    assert is_hypothetical_concept_sku("2500-3500元档待定义新品")
    assert not is_hypothetical_concept_sku("Xiaomi 15", scenario="new_product_pitch", our_product="Xiaomi 15")
    assert not is_hypothetical_concept_sku("REDMI K80", scenario="new_product_pitch")
    assert not is_hypothetical_concept_sku("iQOO Neo10", scenario="new_product_pitch")
    assert not is_hypothetical_concept_sku("vivo S20", scenario="new_product_pitch")
    assert not is_hypothetical_concept_sku("荣耀 Power", scenario="new_product_pitch")
    assert not is_hypothetical_concept_sku("Huawei Nova 13", scenario="new_product_pitch")
    assert not is_hypothetical_concept_sku("PhoneA", scenario="new_product_pitch")


def test_exploratory_new_product_pitch_skips_concept_and_minor_missing_gates(tmp_path: Path) -> None:
    """New-product parameter exploration skips our_product clarification, excludes concept SKUs, and auto-proceeds."""
    tool_calls_seen: List[str] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        if body.get("tools"):
            step_n = len(tool_calls_seen) + 1
            tool_calls_seen.append(f"turn_{step_n}")
            if step_n == 1:
                # Save full specs for REDMI K80 and partial specs for iQOO Neo10 (missing charging_w), none for Nova-Air.
                user_msg = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
                assert "Nova-Air" not in user_msg or "请勿联网搜索该名称" in user_msg
                msg_payload = {
                    "role": "assistant",
                    "reasoning_content": "先搜索对标竞品 REDMI K80 和 iQOO Neo10 的首发价与电池容量。",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_ws_explore",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps(
                                    {
                                        "sku_name": "REDMI K80",
                                        "source_type": "official_spec",
                                        "queries": ["REDMI K80 首发价 电池"],
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        },
                        {
                            "id": "call_ws_explore_2",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps(
                                    {
                                        "sku_name": "iQOO Neo10",
                                        "source_type": "official_spec",
                                        "queries": ["iQOO Neo10 首发价 电池"],
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        },
                    ],
                }
            elif step_n == 2:
                msg_payload = {
                    "role": "assistant",
                    "reasoning_content": "将 REDMI K80 全套参数和 iQOO Neo10 已披露参数入库。",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_save_explore",
                            "type": "function",
                            "function": {
                                "name": "save_specs",
                                "arguments": json.dumps(
                                    {
                                        "specs": [
                                            {"sku_name": "REDMI K80", "field_name": "price_cny", "value": 2499, "evidence_id": "src_001"},
                                            {"sku_name": "REDMI K80", "field_name": "display_refresh_hz", "value": 120, "evidence_id": "src_001"},
                                            {"sku_name": "REDMI K80", "field_name": "supports_ltpo", "value": False, "evidence_id": "src_001"},
                                            {"sku_name": "REDMI K80", "field_name": "battery_mah", "value": 6550, "evidence_id": "src_001"},
                                            {"sku_name": "REDMI K80", "field_name": "charging_w", "value": 90, "evidence_id": "src_001"},
                                            {"sku_name": "iQOO Neo10", "field_name": "price_cny", "value": 2299, "evidence_id": "src_002"},
                                            {"sku_name": "iQOO Neo10", "field_name": "display_refresh_hz", "value": 144, "evidence_id": "src_002"},
                                            {"sku_name": "iQOO Neo10", "field_name": "battery_mah", "value": 6100, "evidence_id": "src_002"},
                                        ]
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                }
            else:
                msg_payload = {
                    "role": "assistant",
                    "reasoning_content": "主力竞品参数已就绪，结束检索以生成新品参数反推报告。",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_fin_explore",
                            "type": "function",
                            "function": {
                                "name": "finish_research",
                                "arguments": json.dumps({"summary": "已集齐对标竞品主力参数。"}, ensure_ascii=False),
                            },
                        }
                    ],
                }
            return httpx.Response(200, json={"choices": [{"message": msg_payload}]})

        sys_txt = str((msgs[0] or {}).get("content") or "") if msgs else ""
        if "clarification_questions" in sys_txt:
            out_obj: Dict[str, Any] = {
                "our_product": None,
                "scenario": "new_product_pitch",
                "core_decision": "基于 2500-3500 元同价位竞品参数分布确定新品参数",
                "target_market": "CN 2500-3500元价位段",
                "target_users": "轻薄长续航用户",
                "audience": "产品立项评审会",
                "candidate_skus": ["Nova-Air", "REDMI K80", "iQOO Neo10"],
                "focus_metrics": ["battery_mah", "price_cny"],
                "constraints": [],
                "rewritten_prompt": "对比 REDMI K80 与 iQOO Neo10 反推 2500-3500 元新机参数。",
                "needs_clarification": True,
                "clarification_reason": "缺少本品型号",
                "clarification_questions": [
                    {"field": "our_product", "question": "请选择本品", "options": ["REDMI K80"], "allow_custom": True}
                ],
                "confidence": 0.92,
            }
        elif "evidence_spans" in sys_txt:
            out_obj = {"executive_summary": "完成新品反推摘要。", "scenario_framing": "new_product_pitch", "claims": [], "recommendations": []}
        else:
            out_obj = {
                "title": "2500-3500 元新机立项参数定义报告",
                "subtitle": "CN · 新品立项策划",
                "tags": ["新品立项", "参数反推"],
                "introduction": "围绕同价位核心竞品展开参数反推。\n\n以下为基于真实数据的建议。",
                "sections": [
                    {
                        "heading": "一、竞争格局与对标定位",
                        "lead_paragraph": "聚焦 2500-3500 元价位段直接竞品。",
                        "subsections": [{"subheading": "1. 样本格局", "paragraphs": ["覆盖 K80 与 Neo10。"], "bullet_points": ["**定位**：中端主力。"]}],
                        "chart_key": None,
                        "takeaway": "竞品定位清晰。",
                    },
                    {
                        "heading": "二、核心产品力梯度",
                        "lead_paragraph": "续航普遍迈入 6100-6550mAh。",
                        "subsections": [{"subheading": "1. 电池与屏幕", "paragraphs": ["均配高刷与大电池。"], "bullet_points": ["**门槛**：6100mAh 起步。"]}],
                        "chart_key": "battery_charging",
                        "takeaway": "电池是核心及格线。",
                    },
                    {
                        "heading": "三、同口径定价空间",
                        "lead_paragraph": "集中在 2299-2499 元主力起售价带。",
                        "subsections": [{"subheading": "1. 价格锚点", "paragraphs": ["存在 2799-2999 元轻薄大电池卡位带。"], "bullet_points": ["**价格带**：2799 元机会窗口。"]}],
                        "chart_key": "price_comparison",
                        "takeaway": "可切入 2799 元缝隙。",
                    },
                    {
                        "heading": "四、真实用户口碑与痛点",
                        "lead_paragraph": "关注厚重与重负载温控。",
                        "subsections": [{"subheading": "1. 口碑对比", "paragraphs": ["轻薄机身与高续航兼得者稀缺。"], "bullet_points": ["**机会点**：轻薄高续航。"]}],
                        "chart_key": "voc_sentiment",
                        "takeaway": "轻薄兼顾大电池是强兴奋点。",
                    },
                    {
                        "heading": "五、立项规格取舍与推荐方案",
                        "lead_paragraph": "建议切入 2699-2999 元价位，标配 6500mAh 电池与 90W 以上快充。",
                        "subsections": [
                            {
                                "subheading": "1. 目标新品推荐参数",
                                "paragraphs": ["对标 REDMI K80 与 iQOO Neo10，推荐轻薄长续航组合。"],
                                "bullet_points": ["**电池快充**：6500mAh + 90W。"],
                            }
                        ],
                        "chart_key": None,
                        "takeaway": "推荐聚焦轻薄长续航差异化。",
                    },
                ],
                "conclusion": "可按上述参数定义立项样机。\n\n优先控制机身厚度。",
            }
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps(out_obj, ensure_ascii=False)}}]})

    llm = StructuredLLMClient(
        LLMConfig(provider="openai", openai_api_key="sk-exp-test", openai_model="deepseek-chat"),
        transport=httpx.MockTransport(_mock_transport),
    )

    class _MockSearcher(AuthoritativeSourceSearcher):
        def resolve_provider(self) -> str:
            return "deepseek"

        def _search_deepseek(
            self,
            sku_name: str,
            source_type: str,
            query: str,
            *,
            ori_question: str = "",
        ) -> List[AuthoritativeSourceHit]:
            _ = (query, ori_question)
            hit = self._make_hit(
                sku_name=sku_name,
                source_type=source_type,  # type: ignore[arg-type]
                url="https://www.ithome.com/0/800/001.htm" if "K80" in sku_name else "https://www.ithome.com/0/800/002.htm",
                title=f"{sku_name} 官方规格",
                published_at="2025-11-01",
                snippet=f"{sku_name} 2499 元 6550mAh 电池。",
                snapshot_text=f"{sku_name} 官方参数：首发价 2499 元，电池 6550mAh。",
            )
            return [hit] if hit is not None else []

    env = create_env_backend("explore_01", runs_root=tmp_path / "runs", env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(
            checkpointer=saver,
            llm_client=llm,
            searcher=_MockSearcher(llm_client=llm),
        )
        cfg = {"configurable": {"thread_id": "explore_01"}}
        # Nameless new-product prompt should NEVER block on our_product clarification or keep Nova-Air in candidate_skus!
        out1 = graph.invoke(
            {
                "run_id": "explore_01",
                "runs_root": str(tmp_path / "runs"),
                "env_backend": "local",
                "raw_request": "我想在 2500-3500 元做一款手机，无法确定新品参数，对比 REDMI K80 和 iQOO Neo10 确定新品参数",
                "strict_llm": True,
                "auto_publish_report": True,
                "enable_l2_auditor": False,
            },
            config=cfg,
        )
        intr1 = out1["__interrupt__"][0].value
        assert intr1["type"] == "plan_approval"
        assert intr1["scenario"] == "new_product_pitch"
        plan_skus = [s["sku_name"] for s in intr1["plan"]["candidate_skus"]]
        assert "Nova-Air" not in plan_skus
        assert plan_skus == ["REDMI K80", "iQOO Neo10"]

        # Approving must finish report directly WITHOUT halting at missing_data_resolution!
        out2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        assert "__interrupt__" not in out2
        assert out2.get("published_report_path")
        assert out2.get("written_report")
    finally:
        conn.close()


def test_midflow_goal_revision_and_natural_language_missing_bypass(tmp_path: Path) -> None:
    """Mid-flow chat adjustments reset stale checkpoints cleanly while reusing cached DB specs and allow NL bypass at missing_data."""

    def _router_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        sys_txt = str((msgs[0] or {}).get("content") or "") if msgs else ""
        user_txt = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
        if "意图路由中枢" in sys_txt:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "action": "propose_plan",
                                        "needs_quick_search": False,
                                        "search_queries": [],
                                        "search_sku_hint": "",
                                        "reason": "更新研究计划",
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )
        if "clarification_questions" in sys_txt:
            if "确定新品" in user_txt or "反推" in user_txt:
                out = {
                    "our_product": "2500-3500元档待定义新品",
                    "scenario": "new_product_pitch",
                    "core_decision": "基于同价格带区间确定新品参数",
                    "target_market": "CN 2500-3500元",
                    "candidate_skus": ["REDMI K80", "iQOO Neo10"],
                    "focus_metrics": ["price_cny", "battery_mah"],
                    "rewritten_prompt": "基于市场同价格带区间反推新品参数。",
                    "needs_clarification": False,
                    "clarification_questions": [],
                    "confidence": 0.95,
                }
            else:
                out = {
                    "our_product": "REDMI K80",
                    "scenario": "feature_launch",
                    "core_decision": "对比高刷与电池规格",
                    "target_market": "CN 2500-3500元",
                    "candidate_skus": ["REDMI K80", "iQOO Neo10"],
                    "focus_metrics": ["battery_mah"],
                    "rewritten_prompt": "对比 REDMI K80 与 iQOO Neo10 规格。",
                    "needs_clarification": False,
                    "clarification_questions": [],
                    "confidence": 0.95,
                }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(out, ensure_ascii=False)}}]})
        if "evidence_spans" in sys_txt:
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"executive_summary": "完成", "scenario_framing": "new_product_pitch", "claims": [], "recommendations": []}, ensure_ascii=False)}}]})
        wr_out = {
            "title": "新品立项分析报告",
            "subtitle": "新品立项策划",
            "tags": ["新品立项"],
            "introduction": "引言段落。\n\n摘要说明。",
            "sections": [
                {
                    "heading": "一、总结与推荐配置",
                    "lead_paragraph": "给出推荐参数。",
                    "subsections": [{"subheading": "1. 配置定义", "paragraphs": ["建议 6500mAh 电池。"], "bullet_points": ["**核心**：续航优先。"]}],
                    "chart_key": None,
                    "takeaway": "推荐大电池轻薄方向。",
                }
            ],
            "conclusion": "结语第一段。\n\n结语第二段。",
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(wr_out, ensure_ascii=False)}}]})

    llm = StructuredLLMClient(
        LLMConfig(provider="openai", openai_api_key="sk-midflow", openai_model="deepseek-chat"),
        transport=httpx.MockTransport(_router_handler),
    )
    mgr = WorkflowSessionManager(runs_root=str(tmp_path / "runs"), llm_client=llm)
    srv = WorkbenchServer(manager=mgr)
    try:
        # Verify UI maps new_product_pitch properly
        with _make_mock_http_client(srv) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert 'new_product_pitch: "新品立项"' in home.text

        # Step A: start initial run paused at plan_approval (feature_launch)
        r1 = mgr.start_run("对比 REDMI K80 和 iQOO Neo10", run_id="midflow_01", auto_publish=True)
        assert r1["interrupt"]["type"] == "plan_approval"
        assert r1["interrupt"]["scenario"] == "feature_launch"

        # Seed cached specs in DB to verify clean re-plan preserves DB specs across checkpoint reset
        env = mgr._sessions["midflow_01"]["env"]
        db = RunDatabase(env)
        ingest_html_snapshot(
            env,
            db,
            evidence_id="src_cached_1",
            raw_html="<p>REDMI K80 首发价 2499 元</p>",
            source_type="official_spec",
            sku_name="REDMI K80",
            original_url="https://www.mi.com/k80",
            sensitivity="public",
        )
        db.save_spec("REDMI K80", "price_cny", 2499, "CNY", "src_cached_1", {"price_type": "launch"})

        # Step B: adjust goal in mid-flow chat -> must cleanly re-plan as new_product_pitch & preserve DB specs!
        r2 = mgr.handle_chat_turn(
            "我的报告目的需要修改，我的目的在于基于市场上同价格带的区间来确定新品的参数",
            run_id="midflow_01",
            strict_llm=False,
        )
        assert r2["interrupt"]["type"] == "plan_approval"
        assert r2["interrupt"]["scenario"] == "new_product_pitch"
        assert "REDMI K80" in [s["sku_name"] for s in r2["interrupt"]["plan"]["candidate_skus"]]
        assert RunDatabase(env).get_specs("REDMI K80")["price_cny"]["value"] == 2499

        # Step C: verify natural-language bypass when paused at genuine missing_data_resolution
        tool_turns = 0

        def _missing_flow_transport(request: httpx.Request) -> httpx.Response:
            nonlocal tool_turns
            body = json.loads(request.content.decode("utf-8"))
            msgs = body.get("messages") or []
            if body.get("tools"):
                tool_turns += 1
                msg_p = {
                    "role": "assistant",
                    "reasoning_content": "暂未抓到完整参数，先结束检索。",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_fin_miss_{tool_turns}",
                            "type": "function",
                            "function": {"name": "finish_research", "arguments": json.dumps({"summary": "缺参结束"})},
                        }
                    ],
                }
                return httpx.Response(200, json={"choices": [{"message": msg_p}]})
            sys_txt = str((msgs[0] or {}).get("content") or "") if msgs else ""
            if "clarification_questions" in sys_txt:
                out = {
                    "our_product": "Xiaomi 15",
                    "scenario": "feature_launch",
                    "core_decision": "对比电池和定价",
                    "target_market": "CN",
                    "candidate_skus": ["Xiaomi 15", "OPPO Find X8"],
                    "rewritten_prompt": "对比 Xiaomi 15 与 OPPO Find X8。",
                    "needs_clarification": False,
                    "clarification_questions": [],
                    "confidence": 0.95,
                }
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(out, ensure_ascii=False)}}]})
            if "evidence_spans" in sys_txt:
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"executive_summary": "完成", "scenario_framing": "new_product_pitch", "claims": [], "recommendations": []}, ensure_ascii=False)}}]})
            wr = {
                "title": "新品立项分析报告",
                "subtitle": "新品立项策划",
                "tags": ["新品立项"],
                "introduction": "引言段落。\n\n摘要说明。",
                "sections": [
                    {
                        "heading": "一、推荐参数定义",
                        "lead_paragraph": "探索完成。",
                        "subsections": [{"subheading": "1. 配置", "paragraphs": ["建议 6500mAh。"], "bullet_points": ["**续航**：6500mAh。"]}],
                        "chart_key": None,
                        "takeaway": "完成探索。",
                    }
                ],
                "conclusion": "结语第一段。\n\n结语第二段。",
            }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(wr, ensure_ascii=False)}}]})

        llm_miss = StructuredLLMClient(
            LLMConfig(provider="openai", openai_api_key="sk-miss", openai_model="deepseek-chat"),
            transport=httpx.MockTransport(_missing_flow_transport),
        )
        mgr2 = WorkflowSessionManager(runs_root=str(tmp_path / "runs2"), llm_client=llm_miss)
        try:
            r_init = mgr2.start_run("对比 Xiaomi 15 和 OPPO Find X8 的电池和定价", run_id="miss_nl_01", auto_publish=True, strict_llm=True)
            assert r_init["interrupt"]["type"] == "plan_approval"
            r_miss = mgr2.resume_run("miss_nl_01", {"approved": True})
            assert r_miss["interrupt"]["type"] == "missing_data_resolution"

            r_bypass = mgr2.handle_chat_turn(
                "我已经明确说了无法确定新品参数，直接基于已有数据探索生成报告",
                run_id="miss_nl_01",
            )
            assert r_bypass["status"] == "completed"
            detail_bypass = mgr2.get_run_detail("miss_nl_01")
            assert detail_bypass["brief"]["scenario"] == "new_product_pitch"
            assert detail_bypass["brief"]["core_decision"] == "我已经明确说了无法确定新品参数，直接基于已有数据探索生成报告"
        finally:
            mgr2.close_all()
    finally:
        mgr.close_all()
