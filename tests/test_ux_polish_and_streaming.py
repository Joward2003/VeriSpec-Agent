"""Tests for auto-growing 8-line composer, clean report prose without src/recalc, and live SSE CoT streaming."""

from __future__ import annotations

import json
import time
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import Mock, patch
from zipfile import ZipFile

import httpx

from core.db import RunDatabase
from core.env import create_env_backend
from core.llm import LLMConfig, StructuredLLMClient, llm_stream_context
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    EvidenceRecord,
    EvidenceSpan,
    ResearchBrief,
    ResearchPlan,
    VerificationStatus,
)
from core.writer_agent import ReportWriterAgent, strip_internal_ref_tokens
from workbench.exporter import DEFAULT_TEMPLATE_PATH
from workbench.office_exporter import export_report_docx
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


def test_strip_internal_ref_tokens_and_clean_docx(tmp_path: Path) -> None:
    """Internal provenance IDs and recalc sections are stripped from written reports, DOCX, and template."""
    raw = "该机型在同档具备续航优势 [src_003][src_010]，且首发价差明显（src_005，claim_001）。"
    cleaned = strip_internal_ref_tokens(raw)
    assert "src_" not in cleaned
    assert "claim_" not in cleaned
    assert "()" not in cleaned
    assert "（）" not in cleaned
    assert "续航优势" in cleaned

    env = create_env_backend("clean_docx_01", runs_root=tmp_path / "runs", env_backend="local")
    db = RunDatabase(env)
    env.write_text("snapshots/src_001.html", "<html><body>Xiaomi 15 Pro</body></html>")
    env.write_text("snapshots/src_001.txt", "Xiaomi 15 Pro 官方首发价 5299 元，配备 6100mAh 电池与 90W 快充。")
    db.save_evidence(
        EvidenceRecord(
            evidence_id="src_001",
            sku_name="Xiaomi 15 Pro",
            source_type="official_spec",
            original_url="https://www.mi.com/xiaomi-15-pro",
            captured_at="2026-12-01T10:00:00Z",
            published_at="2026-11-01",
            snapshot_html_path="snapshots/src_001.html",
            plain_text_path="snapshots/src_001.txt",
            sha256="a" * 64,
            sensitivity="public",
        )
    )
    db.save_spec("Xiaomi 15 Pro", "price_cny", 5299, "CNY", "src_001", {"channel": "official"})
    db.save_spec("Xiaomi 15 Pro", "battery_mah", 6100, "mAh", "src_001", {"channel": "official"})
    brief = ResearchBrief(
        brief_id="b_clean",
        our_product="Xiaomi 15 Pro",
        scenario="feature_launch",
        target_market="5000-6500元",
        target_users="旗舰换机用户",
        core_decision="验证纯净正文导出",
        audience="产品团队",
    )
    plan = ResearchPlan(
        plan_version=1,
        brief_id="b_clean",
        candidate_skus=[{"sku_name": "Xiaomi 15 Pro", "role": "我方基准", "selection_reason": "core"}],
        sub_questions=[{"id": "sq_spec", "question": "核心规格"}],
        approved=True,
    )
    claims = [
        AuditableClaim(
            claim_id="claim_001",
            sub_question_id="sq_spec",
            claim_type="fact",
            claim_text="Xiaomi 15 Pro 首发价 5299 元。",
            business_impact="价格锚点",
            evidence_spans=[
                EvidenceSpan(
                    evidence_id="src_001",
                    exact_quote="Xiaomi 15 Pro 官方首发价 5299 元",
                    dom_locator="body > p:nth-child(1)",
                )
            ],
            verification=VerificationStatus(source_exists=True, quote_exact_match=True, semantic_support="supported"),
        )
    ]
    recs = [
        ActionRecommendation(
            rec_id="rec_001",
            action_tag="Keep",
            recommendation_text="保留 6100mAh 电池优势 [src_001]",
            supporting_claim_ids=["claim_001"],
            expected_benefit="高续航口碑",
            tradeoffs="重量微增",
            validation_conditions="两小时游戏稳定",
            publishable=True,
        )
    ]

    class _DirtyRefWriterLLM:
        active_provider = "openai:mock"

        def complete_json(self, **_kwargs: Any) -> Dict[str, Any]:
            sec = lambda h: {  # noqa: E731
                "heading": h,
                "lead_paragraph": f"{h}核心判断 [src_003][src_010]。",
                "subsections": [
                    {
                        "subheading": "1. 分析展开",
                        "paragraphs": ["据官方规格页数据，6100mAh 构成优势 [src_001]。"],
                        "bullet_points": ["**核心优势**：90W 快充加持 [src_003]"],
                    }
                ],
                "chart_key": "price_comparison" if "三" in h else None,
                "takeaway": "建议维持现配置 [src_010]。",
            }
            return {
                "title": "Xiaomi 15 Pro 上线分析报告 [src_001]",
                "subtitle": "5000-6500元价位段",
                "tags": ["手机行业"],
                "introduction": "引言第一段 [src_003]。\n\n引言第二段。",
                "sections": [sec("一、竞争格局"), sec("二、产品力"), sec("三、定价策略"), sec("四、用户口碑"), sec("五、决策清单")],
                "conclusion": "结语总结 [src_010]。",
            }

    wr = ReportWriterAgent(llm_client=_DirtyRefWriterLLM()).write_report(  # type: ignore[arg-type]
        brief=brief,
        plan=plan,
        env=env,
        db=db,
        claims=claims,
        recommendations=recs,
        analysis_gaps=[],
    )
    assert "src_" not in wr.markdown
    assert "src_" not in wr.title

    docx_path = export_report_docx(
        env,
        db,
        output_rel_path="exports/clean_test.docx",
        run_id="clean_docx_01",
        brief_dict=brief.model_dump(),
        plan_dict=plan.model_dump(),
        plan_version=1,
        report_version=1,
        report_content_sha256="abcdef123456",
        written_report=wr.model_dump(),
    )
    with ZipFile(docx_path, "r") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        assert "本文目录" in doc_xml
        assert "引言" in doc_xml
        assert "结语" in doc_xml
        assert "复算" not in doc_xml
        assert "src_0" not in doc_xml
        assert "5. 关键发现" not in doc_xml

    tpl_text = DEFAULT_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "hasFullArticle" in tpl_text


def test_openai_sse_streaming_with_llm_stream_context() -> None:
    """StructuredLLMClient streams SSE reasoning_content, content, and tool_calls incrementally when llm_stream_context is active."""
    sse_lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"先查官网"}}]}\n\n',
        'data: {"choices":[{"delta":{"reasoning_content":"再查酷安"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"准备检索"}}]}\n\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_1","type":"function","function":{"name":"web_search","arguments":"{\\"sku_name\\":"}}]}}]}\n\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"Xiaomi 15\\"}"}}]}}]}\n\n',
        "data: [DONE]\n\n",
    ]
    sse_payload = "".join(sse_lines).encode("utf-8")

    def _sse_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body.get("stream") is True
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse_payload)

    client = StructuredLLMClient(
        LLMConfig(provider="openai", openai_api_key="sk-stream-test", openai_model="deepseek-reasoner"),
        transport=httpx.MockTransport(_sse_handler),
    )
    deltas: List[Dict[str, Any]] = []
    with llm_stream_context(deltas.append):
        resp = client.complete_with_tools(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "web_search"}}],
        )

    assert resp["reasoning_content"] == "先查官网再查酷安"
    assert resp["content"] == "准备检索"
    assert len(resp["tool_calls"]) == 1
    assert resp["tool_calls"][0]["function"]["name"] == "web_search"
    assert json.loads(resp["tool_calls"][0]["function"]["arguments"]) == {"sku_name": "Xiaomi 15"}
    assert len(deltas) >= 1
    assert deltas[-1]["reasoning_content"] == "先查官网再查酷安"


def test_composer_autoresize_html_and_start_async_inplace_progress(tmp_path: Path) -> None:
    """Web UI uses 8-line auto-resizing textareas and /api/start_async updates step_id items in place."""
    mgr = WorkflowSessionManager(
        runs_root=str(tmp_path / "runs"),
        llm_client=StructuredLLMClient(LLMConfig(provider="auto")),
    )
    srv = WorkbenchServer(manager=mgr)
    try:
        # Check in-place step_id replacement in _on_graph_progress.
        mgr._on_graph_progress(
            "r_live",
            {"phase_text": "正在思考", "trace_item": {"step_id": "s1", "title": "步骤1", "stdout": "正在执行中…"}},
        )
        mgr._on_graph_progress(
            "r_live",
            {"phase_text": "步骤1完成", "trace_item": {"step_id": "s1", "title": "步骤1", "stdout": "完成结果"}},
        )
        prog_live = mgr.get_run_progress("r_live")
        assert prog_live["seq"] == 2
        assert len(prog_live["live_trace"]) == 1
        assert prog_live["live_trace"][0]["stdout"] == "完成结果"

        with _make_mock_http_client(srv) as client:
            home = client.get("/")
            assert home.status_code == 200
            html = home.text
            assert 'id="raw-request" class="composer-input"' in html
            assert '<textarea id="chat-follow-input" class="composer-input"' in html
            assert "max-height: 188px;" in html
            assert "autoResizeComposer" in html
            assert "e.isComposing" in html
            assert "/api/chat_turn_async" in html

            started = client.post(
                "/api/start_async",
                json={"raw_request": "对比 Xiaomi 15 Pro 和 OPPO Find X8 的电池和定价", "auto_publish": True},
            )
            assert started.status_code == 200
            run_id = started.json()["run_id"]
            prog: Dict[str, Any] = {}
            for _ in range(80):
                prog = client.get(f"/api/runs/{run_id}/progress").json()
                if prog["status"] in {"done", "error"}:
                    break
                time.sleep(0.05)
            assert prog["status"] == "done"
            assert prog["result"]["status"] == "interrupted"
            assert prog["result"]["interrupt"]["type"] == "plan_approval"
    finally:
        mgr.close_all()
