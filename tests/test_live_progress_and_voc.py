"""Tests for Milestone 3: HTML boilerplate stripping, VoC sources, 3x3 search quota, and live async progress."""

from __future__ import annotations

import json
import time
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import Mock, patch

import httpx

from core.collector import sanitize_html_and_extract_text
from core.db import RunDatabase
from core.env import create_env_backend
from core.llm import LLMConfig, StructuredLLMClient
from core.research_agent import AutonomousResearchAgent
from core.schemas import ResearchBrief, ResearchPlan
from core.search import AuthoritativeSourceRegistry, AuthoritativeSourceSearcher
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


def test_collector_strips_nav_header_footer_aside() -> None:
    """Boilerplate nav/header/footer/aside tags are stripped so article specs and VoC dominate."""
    raw_html = (
        "<html><body>"
        "<header>TOP_NAV_NOISE_MENU</header>"
        "<nav>SIDEBAR_LINK_SPAM</nav>"
        "<aside>ADVERTISEMENT_BANNER</aside>"
        "<main><article><p>Apple iPhone 16 电池容量实测拆解为 3561mAh，重负载温控表现稳定。</p></article></main>"
        "<footer>COPYRIGHT_FOOTER_NOISE</footer>"
        "</body></html>"
    )
    clean_html, plain_text = sanitize_html_and_extract_text(raw_html)
    for noise in ("TOP_NAV_NOISE_MENU", "SIDEBAR_LINK_SPAM", "ADVERTISEMENT_BANNER", "COPYRIGHT_FOOTER_NOISE"):
        assert noise not in plain_text
        assert noise not in clean_html
    assert "3561mAh" in plain_text


def test_authoritative_registry_allows_expanded_voc_and_teardown_domains() -> None:
    """Expanded VoC/community and tech teardown domains classify under tier_2_media_and_channel."""
    registry = AuthoritativeSourceRegistry()
    for url in (
        "https://www.coolapk.com/feed/12345",
        "https://zhuanlan.zhihu.com/p/987654",
        "https://post.smzdm.com/p/aabbcc",
        "https://news.mydrivers.com/1/999/999001.htm",
    ):
        classified = registry.classify_domain(url)
        assert classified is not None, f"Expected allowed domain for {url}"
        tier, score = classified
        assert tier == "tier_2_media_and_channel"
        assert score > 0.5
    assert registry.classify_domain("https://baijiahao.baidu.com/s?id=123") is None


def test_research_agent_enforces_3x3_quota_voc_and_4000_preview(tmp_path: Path) -> None:
    """ResearchAgent caps single-SKU searches at 3 per round, returns 4000-char fetch preview, and emits progress."""

    class _QuotaToolLLM(StructuredLLMClient):
        def __init__(self) -> None:
            super().__init__(LLMConfig(provider="auto"))
            self.step = 0

        @property
        def active_provider(self) -> Optional[str]:
            return "openai"

        def complete_with_tools(
            self,
            *,
            messages: List[Dict[str, Any]],
            tools: List[Dict[str, Any]],
            temperature: float = 0.2,
        ) -> Dict[str, Any]:
            _ = (messages, tools, temperature)
            self.step += 1
            if self.step == 1:
                return {
                    "reasoning_content": "先搜索 Xiaomi 15 Pro 的用户口碑并故意触发超过 3 次配额的第二次搜索。",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_ws_1",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps(
                                    {
                                        "sku_name": "Xiaomi 15 Pro",
                                        "source_type": "community_post",
                                        "queries": ["q1", "q2", "q3"],
                                    }
                                ),
                            },
                        },
                        {
                            "id": "call_ws_over",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps(
                                    {
                                        "sku_name": "Xiaomi 15 Pro",
                                        "source_type": "official_spec",
                                        "queries": ["q4_should_block"],
                                    }
                                ),
                            },
                        },
                        {
                            "id": "call_fetch",
                            "function": {
                                "name": "fetch_url",
                                "arguments": json.dumps(
                                    {
                                        "url": "https://www.coolapk.com/feed/5566",
                                        "sku_name": "Xiaomi 15 Pro",
                                        "source_type": "community_post",
                                    }
                                ),
                            },
                        },
                    ],
                }
            return {
                "reasoning_content": "完成核心校验并结束。",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_fin",
                        "function": {
                            "name": "finish_research",
                            "arguments": json.dumps({"is_complete": False, "summary": "done"}),
                        },
                    }
                ],
            }

    class _MockSearcher(AuthoritativeSourceSearcher):
        def resolve_provider(self) -> Optional[str]:
            return "tavily"

        def _search_tavily(self, sku_name: str, source_type: str, query: str) -> List[Any]:
            _ = query
            hit = self._make_hit(
                sku_name=sku_name,
                source_type=source_type,  # type: ignore[arg-type]
                url="https://www.coolapk.com/feed/9988",
                title="酷安真实机主评测",
                snippet="续航表现稳定，重负载温控良好。",
                snapshot_text="酷安机主反馈：Xiaomi 15 Pro 续航表现稳定，重负载温控良好。",
            )
            return [hit] if hit is not None else []

    long_body = "用户真实体验长文：" + ("A" * 2600) + "TAIL_MARKER_3000"
    fake_html = f"<nav>NAV_NOISE</nav><article><p>{long_body}</p></article>"

    env = create_env_backend("quota_test_01", runs_root=tmp_path / "runs", env_backend="local")
    db = RunDatabase(env)
    llm = _QuotaToolLLM()
    progress_events: List[Dict[str, Any]] = []
    agent = AutonomousResearchAgent(
        llm_client=llm,
        searcher=_MockSearcher(llm_client=llm),
        fetcher=lambda _url: fake_html,
        progress_callback=progress_events.append,
    )
    brief = ResearchBrief(
        brief_id="b1",
        our_product="Xiaomi 15 Pro",
        scenario="feature_launch",
        target_market="CN",
        target_users="旗舰用户",
        core_decision="验证配额与口碑",
        audience="产品评审会（PM / MI）",
    )
    plan = ResearchPlan(
        plan_version=1,
        brief_id="b1",
        candidate_skus=[{"sku_name": "Xiaomi 15 Pro", "role": "我方锚点", "selection_reason": "core"}],
        sub_questions=[{"id": "sq_gap", "question": "用户口碑"}],
    )

    res = agent.run(brief=brief, plan=plan, env=env, db=db, strict_llm=False)

    quota_steps = [s for s in res.agent_trace if s.get("title", "").startswith("联网搜索")]
    assert len(quota_steps) == 2
    blocked_out = json.loads(quota_steps[1]["stdout"])
    assert blocked_out.get("quota_reached") is True

    fetch_steps = [s for s in res.agent_trace if s.get("title", "").startswith("抓取网页")]
    assert len(fetch_steps) == 1
    assert "TAIL_MARKER_3000" in fetch_steps[0]["stdout"]

    ev_list = db.list_evidence(exclude_internal=False)
    assert any(ev.source_type == "community_post" for ev in ev_list)
    assert any(ev.get("trace_item") is not None for ev in progress_events)


def test_async_progress_endpoints_and_clean_shimmer_ui(tmp_path: Path) -> None:
    """Async resume & followup endpoints stream live progress without internal L1/L2 UI jargon."""
    mgr = WorkflowSessionManager(
        runs_root=str(tmp_path / "runs"),
        llm_client=StructuredLLMClient(LLMConfig(provider="auto")),
    )
    srv = WorkbenchServer(manager=mgr)
    try:
        with _make_mock_http_client(srv) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "verispecShimmer" in home.text
            assert "/api/resume_async" in home.text
            assert "/api/followup_async" in home.text
            assert "校验 L1/L2 逐字引文" not in home.text

            start_data = client.post(
                "/api/start",
                json={"raw_request": "评估 Xiaomi 15 Pro 上市前对比 OPPO Find X8 的 120Hz LTPO 与价格带", "auto_publish": True},
            ).json()
            run_id = start_data["run_id"]

            async_res = client.post(
                "/api/resume_async",
                json={"run_id": run_id, "resume": {"approved": True}},
            )
            assert async_res.status_code == 200
            assert async_res.json()["status"] == "running"

            prog: Dict[str, Any] = {}
            for _ in range(80):
                p_resp = client.get(f"/api/runs/{run_id}/progress")
                assert p_resp.status_code == 200
                prog = p_resp.json()
                if prog["status"] in {"done", "error"}:
                    break
                time.sleep(0.05)
            assert prog["status"] == "done"
            assert prog["result"]["status"] == "completed"
            assert "L1/L2" not in prog.get("phase_text", "")

            fu_async = client.post(
                "/api/followup_async",
                json={"run_id": run_id, "message": "精简引言部分，突出价格定位策略", "strict_llm": False},
            )
            assert fu_async.status_code == 200
            fu_prog: Dict[str, Any] = {}
            for _ in range(80):
                p_resp = client.get(f"/api/runs/{run_id}/progress")
                assert p_resp.status_code == 200
                fu_prog = p_resp.json()
                if fu_prog["status"] in {"done", "error"}:
                    break
                time.sleep(0.05)
            assert fu_prog["status"] == "done"
            assert fu_prog["result"]["report_version"] == 2
            assert client.get("/api/runs/missing_run_id/progress").status_code == 404
    finally:
        mgr.close_all()
