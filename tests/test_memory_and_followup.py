"""Tests for Milestone 2: LangGraph SqliteStore memory, session rehydration, multi-turn followup, and anchor SKU."""

from __future__ import annotations

import json
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import Mock, patch

import httpx

from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.llm import LLMConfig, StructuredLLMClient
from core.memory import LangGraphMemoryStore
from workbench.server import WorkbenchServer, WorkflowSessionManager


def _make_mock_http_client(srv: WorkbenchServer) -> httpx.Client:
    """Create an hermetic httpx.Client bound to WorkbenchServer handler via MockTransport."""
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


def test_langgraph_sqlite_store_persists_across_reopen(tmp_path: Path) -> None:
    """LangGraph SqliteStore persists preferences across instance close and reopen."""
    import sqlite3

    db_path = tmp_path / "long_term_memory.sqlite"
    orig_connect = sqlite3.connect
    connect_kwargs: List[Dict[str, Any]] = []

    def _spy_connect(path: Any, **kwargs: Any) -> Any:
        connect_kwargs.append(dict(kwargs))
        return orig_connect(path, **kwargs)

    with patch("core.memory.sqlite3.connect", side_effect=_spy_connect):
        store1 = LangGraphMemoryStore(db_path)
    assert connect_kwargs and connect_kwargs[0].get("isolation_level") is None
    try:
        updated = store1.record_session_preferences(
            our_product="Xiaomi 15 Pro",
            target_market="5000-6500元中国大陆旗舰市场",
            scenario="feature_launch",
            focus_metrics=["120Hz LTPO", "官方首发价差", "续航口碑"],
            candidate_skus=["Xiaomi 15 Pro", "Huawei Mate 70", "Apple iPhone 16"],
        )
        assert updated["last_our_product"] == "Xiaomi 15 Pro"
        assert "5000-6500元中国大陆旗舰市场" in updated["recent_markets"]
    finally:
        store1.close()

    store2 = LangGraphMemoryStore(db_path)
    try:
        loaded = store2.load_preferences()
        assert loaded["last_our_product"] == "Xiaomi 15 Pro"
        assert loaded["last_scenario"] == "feature_launch"
        assert "120Hz LTPO" in loaded["preferred_focus_metrics"]
        hint = store2.format_prompt_hint()
        assert "Xiaomi 15 Pro" in hint
        assert "5000-6500元中国大陆旗舰市场" in hint
    finally:
        store2.close()


def test_session_rehydration_and_followup_api(tmp_path: Path) -> None:
    """Fresh WorkflowSessionManager & HTTP /api/followup rehydrate disk runs and bump report_version."""
    runs_root = tmp_path / "runs"
    mgr1 = WorkflowSessionManager(runs_root=str(runs_root), llm_client=StructuredLLMClient(LLMConfig(provider="auto")))
    try:
        r1 = mgr1.start_run(
            "评估 Xiaomi 15 Pro 上线前对比 OPPO Find X8 和 vivo X200 的 120Hz LTPO、首发价差与发热口碑",
            auto_publish=True,
            strict_llm=False,
        )
        assert r1["status"] == "interrupted"
        assert r1["interrupt"]["type"] == "plan_approval"
        run_id = r1["run_id"]

        r2 = mgr1.resume_run(run_id, {"approved": True})
        assert r2["status"] == "completed"
        assert Path(r2["published_report_path"]).exists()
    finally:
        mgr1.close_all()

    # Simulate server restart: brand-new WorkflowSessionManager with empty _sessions dict.
    mgr2 = WorkflowSessionManager(runs_root=str(runs_root), llm_client=StructuredLLMClient(LLMConfig(provider="auto")))
    srv = WorkbenchServer(manager=mgr2)
    try:
        with _make_mock_http_client(srv) as client:
            # Check HTML UI contains sidebar session list & multi-turn followup wiring.
            home_resp = client.get("/")
            assert home_resp.status_code == 200
            assert 'id="sidebar-session-list"' in home_resp.text
            assert "activeCompletedRunId" in home_resp.text
            assert "sendFollowUp" in home_resp.text

            # Send multi-turn follow-up revision against the rehydrated disk run.
            fu_resp = client.post(
                "/api/followup",
                json={
                    "run_id": run_id,
                    "message": "请将结论改得更直接一些，重点突出首发价格带策略与用户最在意的散热差异",
                    "strict_llm": False,
                },
            )
            assert fu_resp.status_code == 200
            fu_data = fu_resp.json()
            assert fu_data["status"] == "completed"
            assert fu_data["mode"] == "rewrite_only"
            assert fu_data["report_version"] == 2
            assert Path(fu_data["published_report_path"]).exists()
            assert Path(fu_data["published_workbench_path"]).exists()

            v2_json = json.loads(Path(fu_data["published_report_path"]).read_text(encoding="utf-8"))
            assert v2_json["report_version"] == 2
            assert (runs_root / run_id / "exports" / "published_report_v2.docx").exists()
            assert (runs_root / run_id / "exports" / "published_worksheets_v2.xlsx").exists()

            chat_resp = client.get(f"/api/runs/{run_id}/chat")
            assert chat_resp.status_code == 200
            chat_msgs = chat_resp.json()["messages"]
            assert any(m.get("kind") == "followup" and "价格带策略" in (m.get("text") or "") for m in chat_msgs)
            assert any(m.get("badge") == "v2" for m in chat_msgs)

            # Bad run returns 404, empty message returns 400.
            assert client.post(
                "/api/followup",
                json={"run_id": "missing_run", "message": "test"},
            ).status_code == 404
            assert client.post(
                "/api/followup",
                json={"run_id": run_id, "message": "   "},
            ).status_code == 400
    finally:
        mgr2.close_all()


def test_intent_planner_preserves_anchor_our_product_in_candidate_skus(tmp_path: Path) -> None:
    """When intent LLM returns only competitors in candidate_skus, our_product is still included first."""

    class _CompetitorOnlyIntentLLM(StructuredLLMClient):
        def __init__(self) -> None:
            super().__init__(LLMConfig(provider="auto"))

        @property
        def active_provider(self) -> Optional[str]:
            return "openai"

        def complete_json(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            tools: Any = None,
            temperature: float = 0.0,
        ) -> Dict[str, Any]:
            _ = (system_prompt, user_prompt, tools, temperature)
            return {
                "_provider": "openai",
                "_reasoning_content": "识别基准机型与竞品对标列表。",
                "our_product": "Xiaomi 15 Pro",
                "scenario": "feature_launch",
                "core_decision": "评估 Xiaomi 15 Pro 在 5000-6500 元价位段相对竞品的配置与定价策略",
                "target_market": "中国大陆 5000-6500 元旗舰市场",
                "target_users": "重度游戏与高端影像换机用户",
                "audience": "产品评审会（PM / MI）",
                "candidate_skus": ["Huawei Mate 70", "Apple iPhone 16"],
                "focus_metrics": ["官方首发价差", "120Hz LTPO", "续航快充"],
                "constraints": ["锁定中国大陆官方首发价"],
                "rewritten_prompt": "以 Xiaomi 15 Pro 为我方锚点机型，对比 Huawei Mate 70 与 Apple iPhone 16。",
                "needs_clarification": False,
                "clarification_reason": "",
                "clarification_questions": [],
                "confidence": 0.95,
            }

    runs_root = tmp_path / "runs"
    run_id = "anchor_sku_test"
    env = create_env_backend(run_id, runs_root=runs_root, env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(
            checkpointer=saver,
            llm_client=_CompetitorOnlyIntentLLM(),
        )
        res = graph.invoke(
            {
                "run_id": run_id,
                "runs_root": str(runs_root),
                "env_backend": "local",
                "raw_request": "以 Xiaomi 15 Pro 为主，对比 Huawei Mate 70 和 iPhone 16",
                "memory_hint": "近期常看机型：Xiaomi 15 Pro",
            },
            config={"configurable": {"thread_id": run_id}},
        )
        plan = res["__interrupt__"][0].value["plan"]
        sku_names: List[str] = [s["sku_name"] for s in plan["candidate_skus"]]
        assert "Xiaomi 15 Pro" in sku_names
        assert sku_names[0] == "Xiaomi 15 Pro"
        assert "Huawei Mate 70" in sku_names
        assert "Apple iPhone 16" in sku_names
    finally:
        conn.close()
