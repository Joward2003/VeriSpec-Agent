"""Tests for Conversational Advisor Router, Mandatory Plan Approval Gates, and Review Queue removal."""

from __future__ import annotations

import time
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional
from unittest.mock import Mock, patch

import httpx

from core.conversation_router import classify_turn_intent
from core.llm import LLMConfig, StructuredLLMClient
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


def test_router_distinguishes_explore_praise_qa_edit_and_new_model() -> None:
    """Router accurately separates exploration, praise/Q&A, new-model proposal, and report edits."""
    offline = StructuredLLMClient(LLMConfig(provider="auto"))

    # Pre-report exploration -> chat_or_explore
    d1 = classify_turn_intent(
        "我想做个 3000 元轻薄手机，还不确定对标谁，最近有哪些机型？",
        has_existing_report=False,
        llm_client=offline,
    )
    assert d1.action == "chat_or_explore"
    assert d1.needs_quick_search is True

    # Pre-report explicit research request -> propose_plan
    d2 = classify_turn_intent(
        "以 Xiaomi 15 Pro 为基准对比 OPPO Find X8 出一份竞品评估报告",
        has_existing_report=False,
        llm_client=offline,
    )
    assert d2.action == "propose_plan"

    # Post-report praise -> chat_or_explore (no search, no report mutation)
    d3 = classify_turn_intent(
        "你真棒！",
        has_existing_report=True,
        existing_skus=["Xiaomi 15 Pro", "OPPO Find X8"],
        llm_client=offline,
    )
    assert d3.action == "chat_or_explore"
    assert d3.needs_quick_search is False

    # Post-report follow-up question -> chat_or_explore
    d4 = classify_turn_intent(
        "为什么说 OPPO Find X8 续航表现也不错？",
        has_existing_report=True,
        existing_skus=["Xiaomi 15 Pro", "OPPO Find X8"],
        llm_client=offline,
    )
    assert d4.action == "chat_or_explore"

    # Post-report adding new model -> propose_plan (requires user approval!)
    d5 = classify_turn_intent(
        "把 vivo X200 加进来一起重新对比一下",
        has_existing_report=True,
        existing_skus=["Xiaomi 15 Pro", "OPPO Find X8"],
        llm_client=offline,
    )
    assert d5.action == "propose_plan"

    # Post-report explicit rewrite -> revise_report
    d6 = classify_turn_intent(
        "把第五章精简到 200 字以内，语气更直接一些",
        has_existing_report=True,
        existing_skus=["Xiaomi 15 Pro", "OPPO Find X8"],
        llm_client=offline,
    )
    assert d6.action == "revise_report"


def test_llm_router_guards_new_model_even_if_llm_says_revise() -> None:
    """Safety invariant upgrades LLM revise_report to propose_plan when user asks to add a new model."""

    class _StubRouterLLM(StructuredLLMClient):
        def __init__(self) -> None:
            super().__init__(LLMConfig(provider="auto"))

        @property
        def active_provider(self) -> Optional[str]:
            return "openai"

        def complete_json(self, **_kwargs: Any) -> Dict[str, Any]:
            return {
                "action": "revise_report",
                "needs_quick_search": False,
                "search_queries": [],
                "reason": "stub",
            }

    dec = classify_turn_intent(
        "把 vivo X200 加进来进行对比",
        has_existing_report=True,
        existing_skus=["Xiaomi 15"],
        llm_client=_StubRouterLLM(),
    )
    assert dec.action == "propose_plan"


def test_e2e_conversational_chat_mandatory_approval_and_no_review_queue(tmp_path: Path) -> None:
    """End-to-end chat_turn flow enforces chat separation, plan approval, and removes 审阅队列 UI."""
    mgr = WorkflowSessionManager(
        runs_root=str(tmp_path / "runs"),
        llm_client=StructuredLLMClient(LLMConfig(provider="auto")),
    )
    srv = WorkbenchServer(manager=mgr)
    try:
        with _make_mock_http_client(srv) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "审阅队列" not in home.text
            assert 'id="tab-queue"' not in home.text
            assert "/api/chat_turn_async" in home.text
            assert "incremental_plan_approval" in home.text

            # 1. Exploratory turn -> chat_reply (NO plan_approval, NO report yet)
            explore = client.post(
                "/api/chat_turn",
                json={"message": "我想做一个 3000 元左右主打轻薄长续航的中端手机，最近有哪些热门竞品推荐？"},
            ).json()
            assert explore["status"] == "chat_reply"
            assert explore["reply"]
            assert explore["suggested_plan"] is not None
            run_id = explore["run_id"]

            # 2. User approves suggested direction -> proposes plan & STOPS for plan_approval
            plan_turn = client.post(
                "/api/chat_turn",
                json={
                    "run_id": run_id,
                    "message": "请基于 Xiaomi 15、OPPO Find X8 生成正式研究计划",
                    "force_action": "propose_plan",
                    "plan_seed": {
                        "our_product": "Xiaomi 15",
                        "scenario": "feature_launch",
                        "core_decision": "对比 120Hz LTPO 与价格带策略",
                    },
                },
            ).json()
            assert plan_turn["status"] == "interrupted"
            assert plan_turn["interrupt"]["type"] == "plan_approval"

            # 3. User clicks approve -> produces completed v1 report (no second human_review gate)
            res_done = client.post(
                "/api/resume",
                json={"run_id": run_id, "resume": {"approved": True}},
            ).json()
            assert res_done["status"] == "completed"
            v1_path = Path(res_done["published_report_path"])
            assert v1_path.exists()

            # 4. Post-report praise ("你真棒") -> chat_reply, does NOT bump version to v2!
            praise = client.post(
                "/api/chat_turn",
                json={"run_id": run_id, "message": "你真棒"},
            ).json()
            assert praise["status"] == "chat_reply"
            assert praise["can_apply_to_report"] is True
            assert not (tmp_path / "runs" / run_id / "exports" / "published_report_v2.json").exists()

            # 5. Post-report adding a new model -> incremental_plan_approval interrupt (NEVER auto-runs!)
            inc = client.post(
                "/api/chat_turn",
                json={"run_id": run_id, "message": "把 vivo X200 加进来一起对比"},
            ).json()
            assert inc["status"] == "interrupted"
            assert inc["interrupt"]["type"] == "incremental_plan_approval"
            assert "vivo X200" in inc["interrupt"]["new_skus"]
            assert not (tmp_path / "runs" / run_id / "exports" / "published_report_v2.json").exists()

            # 6. Post-report explicit revision command -> revises report via async chat_turn_async -> v2
            rev_async = client.post(
                "/api/chat_turn_async",
                json={"run_id": run_id, "message": "把第五章行动建议改得更简练一些"},
            ).json()
            assert rev_async["status"] == "running"
            prog: Dict[str, Any] = {}
            for _ in range(80):
                prog = client.get(f"/api/runs/{run_id}/progress").json()
                if prog["status"] in {"done", "error"}:
                    break
                time.sleep(0.05)
            assert prog["status"] == "done"
            assert prog["result"]["report_version"] == 2
            assert (tmp_path / "runs" / run_id / "exports" / "published_report_v2.json").exists()
    finally:
        mgr.close_all()
