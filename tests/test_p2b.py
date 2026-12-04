"""P2b multi-scenario generalization, Zero-Tool LLM synthesis, and pre-review hardening tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from langgraph.types import Command

from core.calculator import compute_spec_range_summary
from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.llm import LLMConfig, StructuredLLMClient
from scripts.run_full_pipeline import run_auto_closed_loop, run_compare_scenarios


def _run_scenario_pipeline(
    tmp_path: Path,
    scenario: str,
    *,
    export_mode: str = "internal_review",
    llm_client: StructuredLLMClient | None = None,
) -> tuple[dict, dict, str]:
    run_id = f"p2b_{scenario}_{export_mode}"
    env = create_env_backend(run_id, runs_root=tmp_path, env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver, llm_client=llm_client)
        cfg = {"configurable": {"thread_id": run_id}}
        req = "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑"
        s1 = graph.invoke(
            {
                "run_id": run_id,
                "runs_root": str(tmp_path),
                "env_backend": "local",
                "raw_request": req,
                "brief": {"scenario": scenario},
            },
            config=cfg,
        )
        assert s1["__interrupt__"][0].value["type"] == "plan_approval"
        s2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        intr_rev = s2["__interrupt__"][0].value
        assert intr_rev["type"] == "human_review"
        draft = json.loads(Path(s2["draft_report_path"]).read_text(encoding="utf-8"))

        s3 = graph.invoke(
            Command(
                resume={
                    "report_content_sha256": intr_rev["report_content_sha256"],
                    "reviewer_name": "p2b_auditor",
                    "export_mode": export_mode,
                    "decisions": {
                        cid: {"status": "approved", "comment": "p2b verified"}
                        for cid in intr_rev["claim_ids"]
                    },
                }
            ),
            config=cfg,
        )
        pub = json.loads(Path(s3["published_report_path"]).read_text(encoding="utf-8"))
        wb_html = Path(s3["published_workbench_path"]).read_text(encoding="utf-8")
        return draft, pub, wb_html
    finally:
        conn.close()


def test_p2b_same_three_phones_differentiated_across_three_scenarios(tmp_path: Path) -> None:
    """P2b DoD: passing the exact same 3 phones yields distinct roles, sub-questions, worksheets, and framing."""
    launch_draft, launch_pub, launch_html = _run_scenario_pipeline(tmp_path, "feature_launch")
    pitch_draft, pitch_pub, pitch_html = _run_scenario_pipeline(tmp_path, "new_product_pitch")
    review_draft, review_pub, review_html = _run_scenario_pipeline(tmp_path, "post_launch_review")

    # Same 3 phones selected in all 3 scenarios, with distinct scenario roles.
    launch_roles = [s["role"] for s in launch_draft["plan"]["candidate_skus"]]
    pitch_roles = [s["role"] for s in pitch_draft["plan"]["candidate_skus"]]
    review_roles = [s["role"] for s in review_draft["plan"]["candidate_skus"]]
    assert [s["sku_name"] for s in launch_draft["plan"]["candidate_skus"]] == [
        "Xiaomi 15",
        "OPPO Find X8",
        "vivo X200",
    ]
    assert launch_roles != pitch_roles
    assert pitch_roles != review_roles
    assert launch_roles != review_roles

    # Distinct sub-questions & worksheets.
    launch_ws = {w["worksheet_id"]: w for w in launch_draft["worksheets"]}
    pitch_ws = {w["worksheet_id"]: w for w in pitch_draft["worksheets"]}
    review_ws = {w["worksheet_id"]: w for w in review_draft["worksheets"]}
    assert "ws_battery_gradient" not in launch_ws
    assert pitch_ws["ws_battery_gradient"]["result"] == 400
    assert review_ws["ws_battery_gradient"]["result"] == 400

    # Distinct action tags, framing, and mandatory scenario disclosures in 5-part sections.
    assert launch_pub["published_recommendations"][0]["action_tag"] == "Improve"
    assert pitch_pub["published_recommendations"][0]["action_tag"] == "Investigate"
    assert review_pub["published_recommendations"][0]["action_tag"] == "Investigate"

    pitch_impact = pitch_pub["report_sections"]["business_impact"]
    review_impact = review_pub["report_sections"]["business_impact"]
    assert "初步假设" in pitch_impact["kano_hypothesis_disclaimer"]
    assert len(review_impact["missing_internal_data_checklist"]) >= 3
    assert "五段式决策脉络" in pitch_html
    assert "五段式决策脉络" in review_html
    assert "五段式决策脉络" in launch_html


def test_zero_tool_llm_synthesis_closed_loop_with_grounding_and_fallback(tmp_path: Path) -> None:
    """Mocked OpenAI drives both intent_rewrite and claim_synthesis cleanly; ungrounded outputs fall back."""
    seen_tools_absent: list[bool] = []
    call_stage = {"count": 0}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_tools_absent.append("tools" not in body)
        call_stage["count"] += 1
        sys_msg = body["messages"][0]["content"]
        if "首席市场情报（MI）规划师" in sys_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "our_product": "Xiaomi 15",
                                        "scenario": "new_product_pitch",
                                        "core_decision": "立项阶段对标 OPPO Find X8 与 vivo X200",
                                        "candidate_skus": ["Xiaomi 15", "OPPO Find X8", "vivo X200"],
                                        "rewritten_prompt": "Mocked LLM rewritten research prompt",
                                        "needs_clarification": False,
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        if "search_query_planner" in sys_msg or "权威信源检索规划器" in sys_msg:
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"queries": []})}}]})

        # claim_synthesis call: mix one grounded metric claim and one hallucinated claim (wrong src ID)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "executive_summary": "LLM 综合总结：3 款样本价格与电池梯度明确。",
                                    "scenario_framing": "new_product_pitch",
                                    "claims": [
                                        {
                                            "claim_id": "claim_002",
                                            "sub_question_id": "sq_price",
                                            "claim_type": "metric",
                                            "claim_text": "LLM 生成同口径价格结论：版本总价差为 -300 元，用于锚定立项定价区间。",
                                            "business_impact": "锁定目标价格带区间",
                                            "worksheet_id": "ws_price_diff",
                                            "limitations_and_counterexamples": ["样本内同口径对比，禁外推销量"],
                                            "evidence_spans": [
                                                {
                                                    "evidence_id": "src_001",
                                                    "exact_quote": "Xiaomi 15 官方规格参数页（www.mi.com）：12GB+256GB 官方首发价 4499 元，6.36 英寸 120Hz LTPO 直屏，5400mAh 电池，90W快充。",
                                                    "dom_locator": "main > p:nth-child(1)",
                                                }
                                            ],
                                        },
                                        {
                                            "claim_id": "claim_hallucinated",
                                            "sub_question_id": "sq_spec",
                                            "claim_type": "fact",
                                            "claim_text": "虚构不存在的来源",
                                            "business_impact": "无",
                                            "evidence_spans": [
                                                {"evidence_id": "src_nonexistent", "exact_quote": "fake", "dom_locator": "p"}
                                            ],
                                        },
                                    ],
                                    "recommendations": 1,
                                }
                            )
                        }
                    }
                ]
            },
        )

    llm = StructuredLLMClient(
        LLMConfig(provider="openai", openai_api_key="sk-mock", openai_model="gpt-4o-mini"),
        transport=httpx.MockTransport(_mock_handler),
    )
    draft, pub, _ = _run_scenario_pipeline(tmp_path, "new_product_pitch", llm_client=llm)

    assert all(seen_tools_absent)
    assert draft["synthesis_provider"] == "openai:gpt-4o-mini"
    assert draft["report_sections"]["executive_summary"] == "LLM 综合总结：3 款样本价格与电池梯度明确。"
    claims_by_id = {c["claim_id"]: c for c in draft["claims"]}
    assert "LLM 生成同口径价格结论" in claims_by_id["claim_002"]["claim_text"]
    assert "claim_hallucinated" not in claims_by_id
    assert len(pub["published_claims"]) >= 4
    assert pub["published_recommendations"][0]["action_tag"] == "Investigate"


def test_llm_config_invalid_timeout_falls_back_safely() -> None:
    """Invalid/non-positive/NaN SPECAUDIT_LLM_TIMEOUT strings must fall back to 30.0s."""
    for bad in ("", "abc", "-5", "0", "nan", "inf", "-inf"):
        with patch.dict(os.environ, {"SPECAUDIT_LLM_TIMEOUT": bad}, clear=False):
            cfg = LLMConfig.from_env()
            assert cfg.timeout_seconds == 30.0

    with patch.dict(os.environ, {"SPECAUDIT_LLM_TIMEOUT": "12.5"}, clear=False):
        cfg_ok = LLMConfig.from_env()
        assert cfg_ok.timeout_seconds == 12.5


def test_intent_clarification_loop_reprompts_on_incomplete_or_invalid_resume(tmp_path: Path) -> None:
    """Incomplete or invalid clarification resume payloads must re-prompt instead of crashing."""
    run_id = "clarify_loop_001"
    env = create_env_backend(run_id, runs_root=tmp_path, env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": run_id}}

        s1 = graph.invoke(
            {"run_id": run_id, "runs_root": str(tmp_path), "env_backend": "local", "raw_request": "看看怎么样"},
            config=cfg,
        )
        assert s1["__interrupt__"][0].value["type"] == "intent_clarification"

        # Empty resume payload -> must stay in clarification loop safely.
        s2 = graph.invoke(Command(resume={}), config=cfg)
        assert s2["__interrupt__"][0].value["type"] == "intent_clarification"

        # Invalid scenario + partial fields -> re-interrupts instead of raising ResearchBrief ValidationError.
        s3 = graph.invoke(
            Command(resume={"our_product": "Xiaomi 15", "scenario": "invalid_mode", "core_decision": ""}),
            config=cfg,
        )
        intr3 = s3["__interrupt__"][0].value
        assert intr3["type"] == "intent_clarification"
        assert "scenario" in intr3["missing_fields"]

        # Valid completion advances cleanly to plan_approval.
        s4 = graph.invoke(
            Command(
                resume={
                    "scenario": "new_product_pitch",
                    "core_decision": "新机电池与 120Hz LTPO 立项定位对比",
                    "candidate_skus": "Xiaomi 15, OPPO Find X8",
                }
            ),
            config=cfg,
        )
        assert s4["__interrupt__"][0].value["type"] == "plan_approval"
    finally:
        conn.close()


def test_compute_spec_range_summary_and_boundaries() -> None:
    """compute_spec_range_summary handles valid spans, N/A gaps, filters non-finite floats, and rejects < 2 valid numbers."""
    ws = compute_spec_range_summary(
        "ws_battery_gradient",
        "battery_mah",
        "mAh",
        [
            {"sku_name": "Xiaomi 15", "value": 5400, "evidence_id": "src_001"},
            {"sku_name": "OPPO Find X8", "value": None, "evidence_id": None},
            {"sku_name": "vivo X200", "value": 5800, "evidence_id": "src_007"},
        ],
        {"region": "CN", "channel": "official_store", "price_type": "launch", "date": "2026-11-01"},
    )
    assert ws.result == 400
    assert ws.denominator == 2
    assert "400 mAh" in ws.canonical_statement
    assert "N/A: OPPO Find X8" in (ws.attribution_note or "")

    for bad_num in (float("inf"), float("-inf"), float("nan")):
        ws_inf = compute_spec_range_summary(
            "ws_battery_gradient",
            "battery_mah",
            "mAh",
            [
                {"sku_name": "Xiaomi 15", "value": 5400, "evidence_id": "src_001"},
                {"sku_name": "BadInfSKU", "value": bad_num, "evidence_id": "src_002"},
                {"sku_name": "vivo X200", "value": 5800, "evidence_id": "src_007"},
            ],
            {"region": "CN", "channel": "official_store", "price_type": "launch", "date": "2026-11-01"},
        )
        assert ws_inf.result == 400
        assert ws_inf.denominator == 2
        assert "N/A: BadInfSKU" in (ws_inf.attribution_note or "")

    with pytest.raises(ValueError, match="at least 2 valid numeric records"):
        compute_spec_range_summary(
            "ws_bat_bad",
            "battery_mah",
            "mAh",
            [
                {"sku_name": "Xiaomi 15", "value": 5400, "evidence_id": "src_001"},
                {"sku_name": "OPPO Find X8", "value": True, "evidence_id": "src_002"},
                {"sku_name": "BadInf", "value": float("inf"), "evidence_id": "src_003"},
            ],
            {},
        )


def test_external_demo_redacts_report_sections_constraints_and_internal_skus(tmp_path: Path) -> None:
    """report_sections in external_demo JSON and HTML must omit constraints and audience."""
    run_id = "ext_sections_001"
    env = create_env_backend(run_id, runs_root=tmp_path, env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    secret_constraint = "INTERNAL_MARGIN_TARGET_SECRET_42"
    try:
        graph = build_specaudit_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": run_id}}
        s1 = graph.invoke(
            {
                "run_id": run_id,
                "runs_root": str(tmp_path),
                "env_backend": "local",
                "raw_request": "对标 Xiaomi 15 与 OPPO Find X8 做新机立项",
                "brief": {
                    "our_product": "Xiaomi 15",
                    "scenario": "new_product_pitch",
                    "core_decision": "立项定位评估",
                    "constraints": [secret_constraint],
                    "audience": "内部保密立项会",
                },
            },
            config=cfg,
        )
        assert s1["__interrupt__"][0].value["type"] == "plan_approval"
        s2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        intr = s2["__interrupt__"][0].value
        s3 = graph.invoke(
            Command(
                resume={
                    "report_content_sha256": intr["report_content_sha256"],
                    "reviewer_name": "sec_check",
                    "export_mode": "external_demo",
                    "decisions": {cid: {"status": "approved"} for cid in intr["claim_ids"]},
                }
            ),
            config=cfg,
        )
        pub_text = Path(s3["published_report_path"]).read_text(encoding="utf-8")
        wb_text = Path(s3["published_workbench_path"]).read_text(encoding="utf-8")
        assert secret_constraint not in pub_text
        assert "内部保密立项会" not in pub_text
        assert secret_constraint not in wb_text
        assert "内部保密立项会" not in wb_text
    finally:
        conn.close()


def test_cli_auto_closed_loop_and_compare_scenarios(tmp_path: Path) -> None:
    """run_auto_closed_loop (with auto-clarify) and run_compare_scenarios succeed cleanly."""
    out = run_auto_closed_loop(
        "Xiaomi 15 最近表现不佳",
        runs_root=str(tmp_path),
        env_backend="local",
        run_id="cli_auto_ambig",
    )
    assert Path(out["published_report_path"]).is_file()
    assert Path(out["published_workbench_path"]).is_file()
    assert run_compare_scenarios(runs_root=str(tmp_path), env_backend="local") == 0
