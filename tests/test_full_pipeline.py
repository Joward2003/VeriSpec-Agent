"""End-to-end tests for LLM intent rewriting, clarification popup, authoritative search, and offline HTML workbench."""

from __future__ import annotations

import json
import uuid
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest
from langgraph.types import Command

from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.intent import recognize_and_rewrite_intent
from core.llm import LLMConfig, StructuredLLMClient
from core.prompts import PromptRegistry
from core.search import AuthoritativeSourceSearcher, http_html_fetcher
from scripts.run_full_pipeline import run_demo
from workbench.server import WorkbenchServer, WorkflowSessionManager


def test_yaml_prompt_registry_handles_braces_in_raw_input() -> None:
    """SWE-agent YAML templates must preserve literal JSON {} and safely substitute {{var}}."""
    registry = PromptRegistry()
    assert "intent_rewrite" in registry.list_names()
    assert "search_query_planner" in registry.list_names()
    assert "claim_synthesis" in registry.list_names()

    tpl = registry.get("intent_rewrite")
    raw_input = '分析 {Xiaomi 15} 和 {"target": "OPPO Find X8"} 的 {score} 表现'
    sys_p, user_p = tpl.render(
        {
            "category_context": "smartphone",
            "raw_request": raw_input,
            "existing_brief_json": "{}",
        }
    )
    assert "【标准输出 JSON 格式】" in sys_p
    assert raw_input in user_p
    assert "{{raw_request}}" not in user_p


def test_structured_llm_client_openai_gemini_mock_and_zero_tool() -> None:
    """StructuredLLMClient supports OpenAI + Gemini JSON completions and enforces tools=None."""
    # OpenAI mock
    def _openai_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content.decode("utf-8"))
        assert "tools" not in body
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "our_product": "Xiaomi 15",
                                    "scenario": "feature_launch",
                                    "core_decision": "评估 120Hz LTPO 与重负载温控竞争力",
                                    "candidate_skus": ["Xiaomi 15", "OPPO Find X8"],
                                    "rewritten_prompt": "Structured OpenAI rewrite",
                                    "needs_clarification": False,
                                }
                            )
                        }
                    }
                ]
            },
        )

    oa_client = StructuredLLMClient(
        LLMConfig(provider="openai", openai_api_key="sk-test-key", openai_model="gpt-4o-mini"),
        transport=httpx.MockTransport(_openai_handler),
    )
    with pytest.raises(ValueError, match="Zero-Tool violation"):
        oa_client.complete_json(system_prompt="s", user_prompt="u", tools=["web_search"])

    oa_intent = recognize_and_rewrite_intent(
        "对比 Xiaomi 15 和 OPPO Find X8 的 120Hz LTPO",
        llm_client=oa_client,
    )
    assert oa_intent.our_product == "Xiaomi 15"
    assert oa_intent.rewritten_prompt == "Structured OpenAI rewrite"
    assert oa_intent.provider_used == "openai:gpt-4o-mini"

    # Gemini mock
    def _gemini_handler(request: httpx.Request) -> httpx.Response:
        assert "generateContent" in request.url.path
        assert request.url.params.get("key") == "gm-test-key"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "our_product": "vivo X200",
                                            "scenario": "new_product_pitch",
                                            "core_decision": "4000 元档新机立项对标",
                                            "candidate_skus": ["vivo X200", "OPPO Find X8"],
                                            "rewritten_prompt": "Gemini pitch rewrite",
                                            "needs_clarification": False,
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    gm_client = StructuredLLMClient(
        LLMConfig(provider="gemini", gemini_api_key="gm-test-key", gemini_model="gemini-2.5-flash"),
        transport=httpx.MockTransport(_gemini_handler),
    )
    gm_intent = recognize_and_rewrite_intent("用 vivo X200 对标立项", llm_client=gm_client)
    assert gm_intent.scenario == "new_product_pitch"
    assert gm_intent.provider_used == "gemini:gemini-2.5-flash"


def test_authoritative_search_filters_untrusted_domains_and_mock_tavily() -> None:
    """AuthoritativeSourceSearcher rejects non-allowlisted/blocked domains and fetches clean text."""
    def _tavily_handler(request: httpx.Request) -> httpx.Response:
        if "tavily.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Xiaomi 15 官方规格",
                            "url": "https://www.mi.com/xiaomi-15/specs",
                            "content": "Xiaomi 15 12GB+256GB 官方首发价 4499 元 120Hz LTPO",
                        },
                        {
                            "title": "某百家号小道消息",
                            "url": "https://baijiahao.baidu.com/s?id=12345",
                            "content": "网传涨价 1000 元",
                        },
                        {
                            "title": "未入库野鸡论坛",
                            "url": "https://random-rumor-blog.xyz/post/1",
                            "content": "unverified leak",
                        },
                    ]
                },
            )
        return httpx.Response(200, text="<html><script>bad()</script><body><p>Xiaomi 15 官方首发价 4499 元</p></body></html>")

    transport = httpx.MockTransport(_tavily_handler)
    searcher = AuthoritativeSourceSearcher(
        tavily_api_key="tvly-test-key",
        search_provider="tavily",
        transport=transport,
    )
    hits = searcher.search(["Xiaomi 15"])
    domains = {h.domain for h in hits}
    assert "www.mi.com" in domains
    assert "baijiahao.baidu.com" not in domains
    assert "random-rumor-blog.xyz" not in domains

    # Verify http_html_fetcher blocks non-allowlisted URLs and sanitizes scripts on allowlisted URLs.
    with pytest.raises(PermissionError, match="Blocked non-authoritative"):
        http_html_fetcher("https://baijiahao.baidu.com/s?id=12345", transport=transport)
    fetched = http_html_fetcher("https://www.mi.com/xiaomi-15/specs", transport=transport)
    assert "Xiaomi 15 官方首发价 4499 元" in fetched
    assert "bad()" not in fetched


def test_ambiguous_request_triggers_popup_interrupt_and_resumes_full_pipeline(tmp_path: Path) -> None:
    """Ambiguous '表现不佳' input pauses at intent_clarification with structured options, then completes."""
    run_id = "ambig_e2e_001"
    env = create_env_backend(run_id, runs_root=tmp_path, env_backend="sandbox")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": run_id}}

        s1 = graph.invoke(
            {
                "run_id": run_id,
                "runs_root": str(tmp_path),
                "env_backend": "sandbox",
                "raw_request": "Xiaomi 15 最近表现不佳",
            },
            config=cfg,
        )
        intr1 = s1["__interrupt__"][0].value
        assert intr1["type"] == "intent_clarification"
        assert len(intr1["questions"]) >= 1
        assert "rewritten_prompt" in intr1

        # User picks options in popup modal -> resumes and advances to plan_approval.
        s2 = graph.invoke(
            Command(
                resume={
                    "core_decision": "排查上市首月高负载发热掉帧与 120Hz LTPO 口碑问题",
                    "candidate_skus": "Xiaomi 15, OPPO Find X8, vivo X200",
                }
            ),
            config=cfg,
        )
        intr2 = s2["__interrupt__"][0].value
        assert intr2["type"] == "plan_approval"
        assert "Xiaomi 15" in intr2["rewritten_prompt"]
        assert len(intr2["plan"]["candidate_skus"]) == 3

        s3 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        intr3 = s3["__interrupt__"][0].value
        assert intr3["type"] == "human_review"

        s4 = graph.invoke(
            Command(
                resume={
                    "report_content_sha256": intr3["report_content_sha256"],
                    "reviewer_name": "test_reviewer",
                    "export_mode": "internal_review",
                    "decisions": {cid: {"status": "approved", "comment": "ok"} for cid in intr3["claim_ids"]},
                }
            ),
            config=cfg,
        )
        pub_json = json.loads(Path(s4["published_report_path"]).read_text(encoding="utf-8"))
        assert len(pub_json["published_claims"]) >= 3
        wb_html = Path(s4["published_workbench_path"]).read_text(encoding="utf-8")
        assert 'iframe id="snapshot-frame"' in wb_html
        assert "CSS.highlights" in wb_html
    finally:
        conn.close()


def test_clear_multiphone_request_auto_discovers_authoritative_sources_and_exports_workbench(tmp_path: Path) -> None:
    """Clear 3-flagship NL request skips clarification, searches authoritative fixtures, computes diffs, exports HTML."""
    run_id = "clear_e2e_001"
    env = create_env_backend(run_id, runs_root=tmp_path, env_backend="sandbox")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": run_id}}

        s1 = graph.invoke(
            {
                "run_id": run_id,
                "runs_root": str(tmp_path),
                "env_backend": "sandbox",
                "raw_request": "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑",
            },
            config=cfg,
        )
        intr = s1["__interrupt__"][0].value
        assert intr["type"] == "plan_approval"
        skus = [s["sku_name"] for s in intr["plan"]["candidate_skus"]]
        assert skus == ["Xiaomi 15", "OPPO Find X8", "vivo X200"]

        s2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        intr_rev = s2["__interrupt__"][0].value
        assert intr_rev["type"] == "human_review"

        draft = json.loads(Path(s2["draft_report_path"]).read_text(encoding="utf-8"))
        ws_by_id = {w["worksheet_id"]: w for w in draft["worksheets"]}
        assert ws_by_id["ws_price_diff"]["result"] == -300.0
        assert ws_by_id["ws_ltpo_support"]["result"] == "3/3"

        s3 = graph.invoke(
            Command(
                resume={
                    "report_content_sha256": intr_rev["report_content_sha256"],
                    "reviewer_name": "pm_lead",
                    "export_mode": "internal_review",
                    "decisions": {cid: {"status": "approved", "comment": "ok"} for cid in intr_rev["claim_ids"]},
                }
            ),
            config=cfg,
        )
        wb_html = Path(s3["published_workbench_path"]).read_text(encoding="utf-8")
        assert "createTreeWalker" in wb_html
        assert "frame.srcdoc" in wb_html
        assert "Xiaomi 15" in wb_html
        assert "OPPO Find X8" in wb_html
    finally:
        conn.close()


def test_three_scenarios_differentiated_outputs(tmp_path: Path) -> None:
    """new_product_pitch and post_launch_review emit scenario-tailored sub-questions and disclaimers."""
    for idx, (scenario, expected_phrase) in enumerate(
        (
            ("new_product_pitch", "卡诺模型"),
            ("post_launch_review", "未接入内部销量"),
        ),
        start=1,
    ):
        run_id = f"scen_{idx}"
        env = create_env_backend(run_id, runs_root=tmp_path, env_backend="local")
        saver, conn = create_sqlite_checkpointer(env)
        try:
            graph = build_specaudit_graph(checkpointer=saver)
            cfg = {"configurable": {"thread_id": run_id}}
            s1 = graph.invoke(
                {
                    "run_id": run_id,
                    "runs_root": str(tmp_path),
                    "env_backend": "local",
                    "raw_request": "对标 Xiaomi 15 和 OPPO Find X8 评估 120Hz LTPO 与首发价差",
                    "brief": {
                        "our_product": "Xiaomi 15",
                        "scenario": scenario,
                        "core_decision": "评估产品定位与风险边界",
                    },
                },
                config=cfg,
            )
            assert s1["__interrupt__"][0].value["type"] == "plan_approval"
            s2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
            draft = json.loads(Path(s2["draft_report_path"]).read_text(encoding="utf-8"))
            joined = json.dumps(draft, ensure_ascii=False)
            assert expected_phrase in joined
        finally:
            conn.close()


def test_external_demo_workbench_html_zero_leakage(tmp_path: Path) -> None:
    """external_demo published HTML workbench must strip internal constraints, gaps, and internal_only sources."""
    internal_constraint = "SECRET_CONSTRAINT_PROJECT_PHOENIX_8848"
    internal_source_secret = "SECRET_INTERNAL_COST_STRUCTURE_9911"
    run_id = "ext_html_sec_001"
    env = create_env_backend(run_id, runs_root=tmp_path, env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": run_id}}
        s1 = graph.invoke(
            {
                "run_id": run_id,
                "runs_root": str(tmp_path),
                "env_backend": "local",
                "brief": {
                    "our_product": "PhoneA",
                    "scenario": "feature_launch",
                    "core_decision": "对比 PhoneA 与 PhoneB 的 120Hz LTPO 与价差",
                    "constraints": [internal_constraint],
                },
                "source_targets": [
                    {
                        "evidence_id": "src_pub_1",
                        "sku_name": "PhoneA",
                        "source_type": "official_spec",
                        "original_url": "https://www.mi.com/phonea/specs",
                        "sensitivity": "public",
                        "channel": "official_store",
                        "price_type": "launch",
                        "raw_html": "<p>PhoneA 12GB+256GB 官方首发价 3999 元，支持 120Hz LTPO 屏幕。</p>",
                    },
                    {
                        "evidence_id": "src_pub_2",
                        "sku_name": "PhoneB",
                        "source_type": "official_spec",
                        "original_url": "https://www.oppo.com/cn/phoneb/specs",
                        "sensitivity": "public",
                        "channel": "official_store",
                        "price_type": "launch",
                        "raw_html": "<p>PhoneB 12GB+256GB 官方首发价 4499 元，支持 120Hz LTPO 屏幕。</p>",
                    },
                    {
                        "evidence_id": "src_int_1",
                        "sku_name": "Internal_Proto_X",
                        "source_type": "internal_doc",
                        "original_url": "internal://proto-cost",
                        "sensitivity": "internal_only",
                        "raw_html": f"<p>{internal_source_secret} </script><script>alert(1)</script></p>",
                    },
                ],
            },
            config=cfg,
        )
        assert s1["__interrupt__"][0].value["type"] == "plan_approval"
        s2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        intr_rev = s2["__interrupt__"][0].value
        s3 = graph.invoke(
            Command(
                resume={
                    "report_content_sha256": intr_rev["report_content_sha256"],
                    "reviewer_name": "sec_auditor",
                    "export_mode": "external_demo",
                    "decisions": {cid: {"status": "approved", "comment": "pub"} for cid in intr_rev["claim_ids"]},
                }
            ),
            config=cfg,
        )
        pub_json_text = Path(s3["published_report_path"]).read_text(encoding="utf-8")
        pub_wb_text = Path(s3["published_workbench_path"]).read_text(encoding="utf-8")
        assert internal_constraint not in pub_json_text
        assert internal_source_secret not in pub_json_text
        assert internal_constraint not in pub_wb_text
        assert internal_source_secret not in pub_wb_text
        assert "Internal_Proto_X" not in pub_wb_text
        assert "PhoneA" in pub_wb_text
    finally:
        conn.close()


def test_workbench_http_server_popup_flow(tmp_path: Path) -> None:
    """Exercise the real HTTP handler and its request lifecycle through a mock socket."""
    mgr = WorkflowSessionManager(runs_root=str(tmp_path), env_backend="local")
    srv = WorkbenchServer(mgr)
    with patch("workbench.server.ThreadingHTTPServer", autospec=True) as server_factory:
        server = server_factory.return_value
        server.server_address = ("workbench.test", 8765)
        host, port = srv.start(background=False)
        handler = server_factory.call_args.args[1]

    def handle(request: httpx.Request) -> httpx.Response:
        headers = b"".join(key + b": " + value + b"\r\n" for key, value in request.headers.raw)
        inbound = (
            request.method.encode() + b" " + request.url.raw_path + b" HTTP/1.0\r\n"
            + headers + b"\r\n" + request.read()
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

    try:
        with httpx.Client(base_url=f"http://{host}:{port}", transport=httpx.MockTransport(handle)) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "modal-backdrop" in home.text

            start_resp = client.post(
                "/api/start",
                json={"raw_request": "Xiaomi 15 最近表现不佳"},
            ).json()
            run_id = start_resp["run_id"]
            assert start_resp["status"] == "interrupted"
            assert start_resp["interrupt"]["type"] == "intent_clarification"

            res_clarify = client.post(
                "/api/resume",
                json={
                    "run_id": run_id,
                    "resume": {
                        "core_decision": "排查高负载发热掉帧原因",
                        "candidate_skus": "Xiaomi 15, OPPO Find X8",
                    },
                },
            ).json()
            assert res_clarify["status"] == "interrupted"
            assert res_clarify["interrupt"]["type"] == "plan_approval"

            res_plan = client.post(
                "/api/resume",
                json={"run_id": run_id, "resume": {"approved": True}},
            ).json()
            assert res_plan["status"] == "interrupted"
            intr_rev = res_plan["interrupt"]
            assert intr_rev["type"] == "human_review"

            res_done = client.post(
                "/api/resume",
                json={
                    "run_id": run_id,
                    "resume": {
                        "report_content_sha256": intr_rev["report_content_sha256"],
                        "reviewer_name": "http_reviewer",
                        "export_mode": "internal_review",
                        "decisions": {
                            cid: {"status": "approved", "comment": "ok"} for cid in intr_rev["claim_ids"]
                        },
                    },
                },
            ).json()
            assert res_done["status"] == "completed"

            wb = client.get(f"/runs/{run_id}/workbench")
            assert wb.status_code == 200
            assert 'iframe id="snapshot-frame"' in wb.text
    finally:
        srv.stop()


def test_full_pipeline_cli_demo_smoke(tmp_path: Path) -> None:
    """run_demo executes cleanly without raising exceptions and generates HTML artifacts."""
    rc = run_demo(runs_root=str(tmp_path / f"demo_{uuid.uuid4().hex[:6]}"), env_backend="sandbox")
    assert rc == 0
