"""Tests for real-time execution transparency, interrupt idempotency, Chinese CoT, and zero raw JSON leaks."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import Mock, patch

import httpx
from langgraph.types import Command

from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.llm import (
    CHINESE_COT_INSTRUCTION,
    LLMConfig,
    StructuredLLMClient,
    llm_stream_context,
)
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


def test_collector_live_progress_and_missing_data_resume_idempotency(tmp_path: Path) -> None:
    """collector_node forwards live running/success trace items without TypeError and never re-runs on resume."""
    tool_round_calls = 0

    def _mock_transport_handler(request: httpx.Request) -> httpx.Response:
        nonlocal tool_round_calls
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        has_tools = bool(body.get("tools"))

        if has_tools:
            tool_round_calls += 1
            if tool_round_calls == 1:
                msg_payload = {
                    "role": "assistant",
                    "reasoning_content": "先搜索 Xiaomi 15 Pro 的官方参数，再用 Python 核算整理，随后结束。",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_ws_1",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps(
                                    {
                                        "sku_name": "Xiaomi 15 Pro",
                                        "source_type": "official_spec",
                                        "queries": ["Xiaomi 15 Pro 官方 参数 首发价"],
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        },
                        {
                            "id": "call_py_1",
                            "type": "function",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps(
                                    {
                                        "purpose": "校验首发价数值",
                                        "code": "import json\nprint(json.dumps({'sku': 'Xiaomi 15 Pro', 'price': 5299}))",
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        },
                    ],
                }
            else:
                msg_payload = {
                    "role": "assistant",
                    "reasoning_content": "核心信息已搜集一轮，尚缺 OPPO Find X8 的电池容量与快充参数，结束检索等待确认。",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_fin_1",
                            "type": "function",
                            "function": {
                                "name": "finish_research",
                                "arguments": json.dumps(
                                    {"summary": "已完成检索并确认部分缺失参数。"},
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                }
            return httpx.Response(200, json={"choices": [{"message": msg_payload}]})

        # Zero-tool JSON requests (intent_rewrite, claim_synthesis, writer_agent)
        sys_txt = str((msgs[0] or {}).get("content") or "") if msgs else ""
        if "intent_rewrite" in sys_txt or "clarification_questions" in sys_txt:
            out_obj: Dict[str, Any] = {
                "our_product": "Xiaomi 15 Pro",
                "scenario": "feature_launch",
                "core_decision": "对比 Xiaomi 15 Pro 与 OPPO Find X8 的续航和首发价",
                "target_market": "CN",
                "target_users": "旗舰换机用户",
                "audience": "产品评审会（PM / MI）",
                "candidate_skus": ["Xiaomi 15 Pro", "OPPO Find X8"],
                "focus_metrics": ["price_cny", "battery_mah"],
                "constraints": [],
                "rewritten_prompt": "对比 Xiaomi 15 Pro 与 OPPO Find X8 的官方首发价与电池续航表现。",
                "needs_clarification": False,
                "clarification_reason": "",
                "clarification_questions": [],
                "confidence": 0.96,
            }
        elif "evidence_spans" in sys_txt:
            out_obj = {"executive_summary": "已完成部分参数核对。", "scenario_framing": "特性上线评估", "claims": [], "recommendations": []}
        else:
            out_obj = {
                "title": "Xiaomi 15 Pro vs OPPO Find X8 调研报告",
                "subtitle": "CN · 特性上市评估",
                "tags": ["手机行业", "竞品对标"],
                "introduction": "围绕 Xiaomi 15 Pro 与 OPPO Find X8 展开对比。\n\n以下结合已集齐的公开数据进行分析。",
                "sections": [
                    {
                        "heading": "一、竞争格局与对标样本定位",
                        "lead_paragraph": "两款旗舰直接切入同一价格带。",
                        "subsections": [
                            {
                                "subheading": "1. 对标角色界定",
                                "paragraphs": ["Xiaomi 15 Pro 与 OPPO Find X8 同为旗舰直屏/等深微曲主力。"],
                                "bullet_points": ["**核心聚焦**：续航与价格锚点。"],
                            }
                        ],
                        "chart_key": None,
                        "takeaway": "双机处于直接竞争区间。",
                    }
                ],
                "conclusion": "建议优先补齐缺失口径后发布。\n\n聚焦续航与价格优势。",
            }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "先确认用户诉求边界，再输出严谨的结构化简体中文 JSON 结果。",
                            "content": json.dumps(out_obj, ensure_ascii=False),
                        }
                    }
                ]
            },
        )

    llm_client = StructuredLLMClient(
        LLMConfig(provider="openai", openai_api_key="sk-test-live", openai_model="deepseek-reasoner"),
        transport=httpx.MockTransport(_mock_transport_handler),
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
                url="https://www.mi.com/xiaomi-15-pro/specs",
                title=f"{sku_name} 官方规格参数页",
                snippet="Xiaomi 15 Pro 官方首发价 5299 元，搭载 6100mAh 金沙江电池。",
                snapshot_text="Xiaomi 15 Pro 官方首发价 5299 元，搭载 6100mAh 金沙江电池，支持 120Hz LTPO。",
            )
            return [hit] if hit is not None else []

    events: List[tuple[str, Dict[str, Any]]] = []
    env = create_env_backend("live_trace_01", runs_root=tmp_path / "runs", env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(
            checkpointer=saver,
            llm_client=llm_client,
            searcher=_MockSearcher(llm_client=llm_client),
            progress_callback=lambda rid, ev: events.append((rid, dict(ev))),
        )
        cfg = {"configurable": {"thread_id": "live_trace_01"}}
        out1 = graph.invoke(
            {
                "run_id": "live_trace_01",
                "runs_root": str(tmp_path / "runs"),
                "env_backend": "local",
                "raw_request": "对比 Xiaomi 15 Pro 与 OPPO Find X8 的续航和首发价",
                "strict_llm": True,
                "auto_publish_report": True,
                "enable_l2_auditor": False,
            },
            config=cfg,
        )
        assert out1["__interrupt__"][0].value["type"] == "plan_approval"

        out2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        assert out2["__interrupt__"][0].value["type"] == "missing_data_resolution"

        trace_events = [ev["trace_item"] for _, ev in events if isinstance(ev.get("trace_item"), dict)]
        assert any(t.get("status") == "running" and t.get("tool_name") == "web_search" for t in trace_events)
        assert any(
            t.get("status") == "success"
            and t.get("step_type") == "python"
            and "print(" in str(t.get("code") or "")
            and "5299" in str(t.get("stdout") or "")
            and t.get("exit_code") == 0
            for t in trace_events
        )
        calls_before_resume = tool_round_calls

        events.clear()
        out3 = graph.invoke(Command(resume={"action": "proceed_partial"}), config=cfg)
        assert out3["report_version"] == 1
        # Must NOT re-run AutonomousResearchAgent on proceed_partial resume!
        assert tool_round_calls == calls_before_resume

        downstream_traces = [ev["trace_item"] for _, ev in events if isinstance(ev.get("trace_item"), dict)]
        assert any("verify_claims" in str(t.get("command") or "") for t in downstream_traces)
        assert any("export_bundle" in str(t.get("command") or "") for t in downstream_traces)
        for _, ev in events:
            assert "L1/L2" not in str(ev.get("phase_text") or "")
    finally:
        conn.close()


def test_chinese_cot_injection_and_no_raw_response_body_leak(tmp_path: Path) -> None:
    """StructuredLLMClient injects Simplified Chinese CoT rules and SSE streaming hides raw JSON response bodies."""
    seen_payloads: List[Dict[str, Any]] = []
    sse_bytes = (
        'data: {"choices":[{"delta":{"reasoning_content":"先梳理用户想对比的机型，用中文思考。"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"{\\"reply\\":\\"建议对比 Xiaomi 15 Pro 与 OPPO Find X8。\\",\\"suggested_plan\\":null}"}}]}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    def _sse_handler(request: httpx.Request) -> httpx.Response:
        req_json = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(req_json)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse_bytes)

    client = StructuredLLMClient(
        LLMConfig(provider="openai", openai_api_key="sk-cot-test", openai_model="deepseek-reasoner"),
        transport=httpx.MockTransport(_sse_handler),
    )

    caller_msgs = [{"role": "system", "content": "你是测试助手"}, {"role": "user", "content": "你好"}]
    with llm_stream_context(lambda _d: None):
        resp_tools = client.complete_with_tools(messages=caller_msgs, tools=[])
    assert "中文" in resp_tools["reasoning_content"]
    assert CHINESE_COT_INSTRUCTION in seen_payloads[-1]["messages"][0]["content"]
    # Caller's original message list must not be mutated
    assert caller_msgs[0]["content"] == "你是测试助手"

    # Also test complete_json Chinese CoT rule + long timeout splitting
    long_client = StructuredLLMClient(
        LLMConfig(provider="openai", openai_api_key="sk-cot-test", timeout_seconds=30000.0),
        transport=httpx.MockTransport(_sse_handler),
    )
    with llm_stream_context(lambda _d: None):
        res_json = long_client.complete_json(system_prompt="输出 JSON", user_prompt="测试")
    assert res_json["reply"] == "建议对比 Xiaomi 15 Pro 与 OPPO Find X8。"
    assert CHINESE_COT_INSTRUCTION in seen_payloads[-1]["messages"][0]["content"]
    with long_client._build_http_client() as hc:
        assert hc.timeout.read == 180.0
        assert hc.timeout.connect == 15.0

    # Verify handle_chat_turn streaming never leaks raw JSON {"reply": ...} into live_trace
    def _advisor_handler(request: httpx.Request) -> httpx.Response:
        req_json = json.loads(request.content.decode("utf-8"))
        sys_txt = str((req_json.get("messages") or [{}])[0].get("content") or "")
        if "意图路由中枢" in sys_txt:
            router_json = json.dumps(
                {
                    "action": "chat_or_explore",
                    "needs_quick_search": False,
                    "search_queries": [],
                    "search_sku_hint": "",
                    "reason": "自由讨论",
                },
                ensure_ascii=False,
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": router_json}}]})
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse_bytes)

    mgr = WorkflowSessionManager(
        runs_root=str(tmp_path / "runs"),
        llm_client=StructuredLLMClient(
            LLMConfig(provider="openai", openai_api_key="sk-cot-test", openai_model="deepseek-reasoner"),
            transport=httpx.MockTransport(_advisor_handler),
        ),
    )
    recorded_events: List[Dict[str, Any]] = []
    try:
        out = mgr.handle_chat_turn(
            "帮我聊聊三千元档新机方向",
            progress_cb=lambda ev: recorded_events.append(dict(ev)),
        )
        assert out["status"] == "chat_reply"
        for ev in recorded_events:
            ti = ev.get("trace_item")
            if isinstance(ti, dict):
                assert '{"reply"' not in str(ti.get("stdout") or "")
                assert '{"reply"' not in str(ti.get("reasoning_content") or "")
                assert '{"reply"' not in str(ti.get("terminal_log") or "")
    finally:
        mgr.close_all()


def test_realtime_terminal_trace_ui_markup_and_js_syntax(tmp_path: Path) -> None:
    """Web UI renders collapsible trace-step-card terminal panels, openMap tracking, and valid JS."""
    mgr = WorkflowSessionManager(
        runs_root=str(tmp_path / "runs"),
        llm_client=StructuredLLMClient(LLMConfig(provider="auto")),
    )
    srv = WorkbenchServer(manager=mgr)
    try:
        with _make_mock_http_client(srv) as client:
            home = client.get("/")
            assert home.status_code == 200
            html = home.text
            assert "details.trace-step-card" in html
            assert "trace-status-pill" in html
            assert "userOpenMap" in html
            assert "终端执行输出" in html

            node_bin = shutil.which("node")
            if node_bin is not None:
                scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html)
                assert scripts
                js_file = tmp_path / "web_ui_check.js"
                js_file.write_text("\n".join(scripts), encoding="utf-8")
                proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
                assert proc.returncode == 0, proc.stderr
    finally:
        mgr.close_all()
