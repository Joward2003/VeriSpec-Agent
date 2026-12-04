"""OOXML (.xlsx / .docx) export, redaction, and redesigned workbench UI tests."""

from __future__ import annotations

import base64
import json
import xml.etree.ElementTree as ET
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional
from unittest.mock import Mock, patch
from zipfile import ZipFile

import httpx
from langgraph.types import Command

from core.db import RunDatabase
from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.intent import (
    apply_clarification_answers,
    assign_scenario_candidate_skus,
    recognize_and_rewrite_intent,
)
from core.llm import LLMConfig, StructuredLLMClient
from core.schemas import EvidenceRecord
from core.search import AuthoritativeSourceSearcher
from scripts.run_full_pipeline import run_import_audit_trail
from workbench.exporter import DEFAULT_TEMPLATE_PATH, import_audit_trail_and_publish
from workbench.server import WorkbenchServer, WorkflowSessionManager


def _assert_all_zip_xml_wellformed(zip_path_or_bytes: Path | bytes) -> Dict[str, bytes]:
    raw_bytes = zip_path_or_bytes if isinstance(zip_path_or_bytes, bytes) else zip_path_or_bytes.read_bytes()
    assert raw_bytes.startswith(b"PK\x03\x04")
    members: Dict[str, bytes] = {}
    with ZipFile(BytesIO(raw_bytes), "r") as zf:
        for name in zf.namelist():
            data = zf.read(name)
            members[name] = data
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(data)
    return members


def _parse_xlsx_sheet_names(workbook_xml: bytes) -> list[str]:
    root = ET.fromstring(workbook_xml)
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    return [el.attrib["name"] for el in root.findall(".//s:sheet", ns)]


def _run_graph_to_draft_or_publish(
    runs_root: Path,
    run_id: str,
    *,
    raw_request: str = "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑",
    brief_overrides: Optional[Dict[str, Any]] = None,
    approve_all: bool = False,
    export_mode: str = "internal_review",
) -> tuple[Path, Dict[str, Any], Dict[str, Any]]:
    env = create_env_backend(run_id, runs_root=runs_root, env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": run_id}}
        initial: Dict[str, Any] = {
            "run_id": run_id,
            "runs_root": str(runs_root),
            "env_backend": "local",
            "raw_request": raw_request,
        }
        if brief_overrides is not None:
            initial["brief"] = brief_overrides
        s1 = graph.invoke(initial, config=cfg)
        assert s1["__interrupt__"][0].value["type"] == "plan_approval"
        s2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        assert s2["__interrupt__"][0].value["type"] == "human_review"
        draft_payload = json.loads(Path(s2["draft_report_path"]).read_text(encoding="utf-8"))
        final_state = dict(s2)
        if approve_all:
            intr = s2["__interrupt__"][0].value
            final_state = graph.invoke(
                Command(
                    resume={
                        "report_content_sha256": intr["report_content_sha256"],
                        "reviewer_name": "office_tester",
                        "export_mode": export_mode,
                        "decisions": {
                            cid: {"status": "approved", "comment": "approved"}
                            for cid in intr["claim_ids"]
                        },
                    }
                ),
                config=cfg,
            )
        return runs_root / run_id, draft_payload, final_state
    finally:
        conn.close()


def test_e2e_generates_valid_xlsx_and_docx_and_embeds_in_workbench(tmp_path: Path) -> None:
    """Draft & published workflows emit valid OOXML .xlsx/.docx and embed downloads in HTML."""
    run_dir, _draft, final_state = _run_graph_to_draft_or_publish(
        tmp_path / "runs",
        "office_e2e_01",
        approve_all=True,
        export_mode="internal_review",
    )

    draft_xlsx = run_dir / "exports" / "draft_worksheets_v1.xlsx"
    draft_docx = run_dir / "exports" / "draft_report_v1.docx"
    pub_xlsx = run_dir / "exports" / "published_worksheets_v1.xlsx"
    pub_docx = run_dir / "exports" / "published_report_v1.docx"
    pub_html = Path(final_state["published_workbench_path"])

    for p in (draft_xlsx, draft_docx, pub_xlsx, pub_docx, pub_html):
        assert p.exists(), f"Expected artifact missing: {p}"

    # Verify .xlsx OOXML structure & content
    xlsx_members = _assert_all_zip_xml_wellformed(pub_xlsx)
    sheet_names = _parse_xlsx_sheet_names(xlsx_members["xl/workbook.xml"])
    assert sheet_names == ["核心结论与审阅", "参数对比矩阵", "核算底稿与公式", "信源台账"]

    sheet1_text = xlsx_members["xl/worksheets/sheet1.xml"].decode("utf-8")
    sheet3_text = xlsx_members["xl/worksheets/sheet3.xml"].decode("utf-8")
    sheet4_text = xlsx_members["xl/worksheets/sheet4.xml"].decode("utf-8")
    assert "Xiaomi 15" in sheet1_text
    assert "ws_" in sheet3_text
    assert "<hyperlink" in sheet4_text
    assert "xl/worksheets/_rels/sheet4.xml.rels" in xlsx_members
    assert "https://" in xlsx_members["xl/worksheets/_rels/sheet4.xml.rels"].decode("utf-8")

    # Verify .docx OOXML structure, chart image & 7 editorial sections
    docx_members = _assert_all_zip_xml_wellformed(pub_docx)
    assert "word/document.xml" in docx_members
    assert "word/_rels/document.xml.rels" in docx_members
    assert "word/media/chart1.png" in docx_members
    assert docx_members["word/media/chart1.png"].startswith(b"\x89PNG\r\n\x1a\n")

    doc_text = docx_members["word/document.xml"].decode("utf-8")
    for heading in (
        "1. 执行摘要",
        "2. 调研目标",
        "3. 数据与方法",
        "4. 竞品对照",
        "5. 关键发现",
        "6. 建议与核验",
        "7. 附录与信源",
    ):
        assert heading in doc_text, f"Missing docx section: {heading}"
    assert "FEF3C7" in doc_text
    assert "SpecAudit" in doc_text
    assert "https://" in docx_members["word/_rels/document.xml.rels"].decode("utf-8")

    # Verify HTML workbench contains redesigned shell, AuditTrailExport fields, and valid Office payloads
    html_text = pub_html.read_text(encoding="utf-8")
    assert "export-xlsx-btn" in html_text
    assert "export-report-toggle" in html_text
    assert "claim_decisions" in html_text
    assert "human_review" in html_text
    assert "reviewer_comment" in html_text
    assert "VeriSpec" in html_text
    assert "<svg" in html_text
    tpl_text = DEFAULT_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "VeriSpec" in tpl_text
    assert "<svg" in tpl_text
    assert "claim_decisions" in tpl_text
    assert "human_review" in tpl_text
    assert "reviewer_comment" in tpl_text
    assert "claim_text" in tpl_text
    assert "evidence_spans" in tpl_text
    assert "recommendation_text" in tpl_text
    assert "supporting_claim_ids" in tpl_text
    assert 'nav: "report"' in tpl_text

    start_marker = '<script id="specaudit-payload" type="application/json">'
    raw_json = html_text.split(start_marker, 1)[1].split("</script>", 1)[0].replace("<\\/", "</")
    payload = json.loads(raw_json)
    dl = payload["office_downloads"]
    assert dl["xlsx_filename"].endswith(".xlsx")
    assert dl["docx_filename"].endswith(".docx")
    _assert_all_zip_xml_wellformed(base64.b64decode(dl["xlsx_b64"]))
    _assert_all_zip_xml_wellformed(base64.b64decode(dl["docx_b64"]))


def test_external_demo_redaction_strips_internal_data_from_xlsx_and_docx(tmp_path: Path) -> None:
    """external_demo must exclude internal constraints and internal_only evidence from ALL ZIP members."""
    run_id = "office_redact_01"
    runs_root = tmp_path / "runs"
    run_dir, draft, draft_state = _run_graph_to_draft_or_publish(
        runs_root,
        run_id,
        brief_overrides={
            "constraints": ["CONFIDENTIAL_OFFICE_CONSTRAINT_9901"],
            "our_product": "Xiaomi 15",
            "scenario": "feature_launch",
            "core_decision": "对外路演功能矩阵展示",
        },
        approve_all=False,
    )
    env = create_env_backend(run_id, runs_root=runs_root, env_backend="local")
    db = RunDatabase(env)

    env.write_text("snapshots/src_secret_office_9901.html", "<html><body>SECRET_MEETING_SENTINEL_8842</body></html>")
    env.write_text("snapshots/src_secret_office_9901.txt", "SECRET_MEETING_SENTINEL_8842")
    internal_rec = EvidenceRecord(
        evidence_id="src_secret_office_9901",
        sku_name="Xiaomi 15",
        source_type="internal_doc",
        original_url="https://internal.example.local/secret-meeting-9901",
        captured_at="2026-12-01T00:00:00Z",
        published_at="2026-12-01",
        snapshot_html_path="snapshots/src_secret_office_9901.html",
        plain_text_path="snapshots/src_secret_office_9901.txt",
        sha256="f" * 64,
        sensitivity="internal_only",
    )
    db.save_evidence(internal_rec)

    draft_sha = str(draft_state["report_content_sha256"])
    approve_file = tmp_path / "approve_external.json"
    approve_file.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "plan_version": 1,
                "report_version": 1,
                "report_content_sha256": draft_sha,
                "reviewer_name": "redaction_tester",
                "export_mode": "external_demo",
                "claim_decisions": [
                    {
                        "claim_id": c["claim_id"],
                        "claim_version": c["claim_version"],
                        "human_review": "approved",
                        "reviewer_comment": "approved for external",
                    }
                    for c in draft["claims"]
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert run_import_audit_trail(run_dir, approve_file) == 0

    pub_xlsx = run_dir / "exports" / "published_worksheets_v1.xlsx"
    pub_docx = run_dir / "exports" / "published_report_v1.docx"
    for office_file in (pub_xlsx, pub_docx):
        members = _assert_all_zip_xml_wellformed(office_file)
        for member_name, content in members.items():
            text = content.decode("utf-8", errors="ignore")
            assert "CONFIDENTIAL_OFFICE_CONSTRAINT_9901" not in text, f"Leak in {office_file.name}:{member_name}"
            assert "SECRET_MEETING_SENTINEL_8842" not in text, f"Leak in {office_file.name}:{member_name}"
            assert "internal.example.local" not in text, f"Leak in {office_file.name}:{member_name}"


def test_import_audit_trail_and_publish_returns_office_paths(tmp_path: Path) -> None:
    """Workbench import_audit_trail_and_publish returns both published_xlsx_path and published_docx_path."""
    run_id = "office_pub_api_01"
    runs_root = tmp_path / "runs"
    _run_dir, draft, draft_state = _run_graph_to_draft_or_publish(runs_root, run_id, approve_all=False)
    env = create_env_backend(run_id, runs_root=runs_root, env_backend="local")
    db = RunDatabase(env)
    draft_sha = str(draft_state["report_content_sha256"])

    pub_res = import_audit_trail_and_publish(
        env,
        db,
        draft_payload=draft,
        audit_trail_payload={
            "run_id": run_id,
            "plan_version": 1,
            "report_version": 1,
            "report_content_sha256": draft_sha,
            "reviewer_name": "wb_pub_tester",
            "export_mode": "internal_review",
            "claim_decisions": [
                {
                    "claim_id": c["claim_id"],
                    "claim_version": c["claim_version"],
                    "human_review": "approved",
                    "reviewer_comment": "ok",
                }
                for c in draft["claims"]
            ],
        },
        expected_report_sha256=draft_sha,
    )
    assert pub_res["published"] is True
    assert Path(pub_res["published_xlsx_path"]).exists()
    assert Path(pub_res["published_docx_path"]).exists()


def test_server_desktop_ui_detail_and_office_download_routes(tmp_path: Path) -> None:
    """Server UI exposes redesigned navigation plus /api/runs, /detail, and .xlsx/.docx downloads."""
    mgr = WorkflowSessionManager(runs_root=str(tmp_path), env_backend="local")
    srv = WorkbenchServer(mgr)
    with patch("workbench.server.ThreadingHTTPServer", autospec=True) as server_factory:
        server = server_factory.return_value
        server.server_address = ("workbench.test", 8766)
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
        handler(client_socket, ("127.0.0.1", 23456), server)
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
            assert "VeriSpec" in home.text
            assert "<svg" in home.text
            assert "/assets/hero_research.png" in home.text
            assert "stage-hero" in home.text
            assert "stage-chat" in home.text
            assert "clarify-drawer" in home.text
            assert "openPlanAdjustDrawer" in home.text
            assert "plan_rejected" in home.text
            assert "查看完整报告" in home.text
            assert "智能手机竞品研究工作台" in home.text
            assert "历史报告" in home.text
            assert "server-export-xlsx-btn" in home.text
            assert "modal-backdrop" in home.text

            hero_img_resp = client.get("/assets/hero_research.png")
            assert hero_img_resp.status_code == 200
            assert hero_img_resp.headers["content-type"] == "image/png"
            assert hero_img_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

            res_start = client.post(
                "/api/start",
                json={"raw_request": "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO 与官方首发价差"},
            ).json()
            run_id = res_start["run_id"]
            assert res_start["status"] == "interrupted"

            runs_list = client.get("/api/runs").json()
            assert len(runs_list) == 1
            assert runs_list[0]["run_id"] == run_id

            client.post("/api/resume", json={"run_id": run_id, "resume": {"approved": True}})
            detail = client.get(f"/api/runs/{run_id}/detail").json()
            assert detail["run_id"] == run_id
            assert len(detail["claims"]) >= 1
            assert len(detail["evidence_sources"]) >= 1

            xlsx_resp = client.get(f"/runs/{run_id}/export/worksheets.xlsx")
            assert xlsx_resp.status_code == 200
            assert "spreadsheetml.sheet" in xlsx_resp.headers["content-type"]
            assert ".xlsx" in xlsx_resp.headers["content-disposition"]
            _assert_all_zip_xml_wellformed(xlsx_resp.content)

            docx_resp = client.get(f"/runs/{run_id}/export/report.docx")
            assert docx_resp.status_code == 200
            assert "wordprocessingml.document" in docx_resp.headers["content-type"]
            assert ".docx" in docx_resp.headers["content-disposition"]
            docx_members = _assert_all_zip_xml_wellformed(docx_resp.content)
            assert "word/media/chart1.png" in docx_members

            reports = client.get("/api/reports").json()
            assert any(r["run_id"] == run_id for r in reports)
    finally:
        srv.stop()


def test_history_reports_lists_disk_persisted_runs_and_regenerates_exports(tmp_path: Path) -> None:
    """Fresh server discovers disk-persisted runs in /api/reports and serves preview & on-demand Office exports."""
    runs_root = tmp_path / "runs"
    run_id = "disk_hist_01"
    run_dir, _draft, _final_state = _run_graph_to_draft_or_publish(
        runs_root,
        run_id,
        approve_all=True,
        export_mode="internal_review",
    )
    # Remove generated Office files to prove on-demand disk regeneration works cleanly.
    for p in (run_dir / "exports").glob("*.xlsx"):
        p.unlink()
    for p in (run_dir / "exports").glob("*.docx"):
        p.unlink()

    fresh_mgr = WorkflowSessionManager(runs_root=str(runs_root), env_backend="local")
    srv = WorkbenchServer(fresh_mgr)
    with patch("workbench.server.ThreadingHTTPServer", autospec=True) as server_factory:
        server = server_factory.return_value
        server.server_address = ("workbench.test", 8767)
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
        handler(client_socket, ("127.0.0.1", 34567), server)
        wire.seek(0)
        response_socket = Mock()
        response_socket.makefile.return_value = wire
        with HTTPResponse(response_socket) as response:
            response.begin()
            return httpx.Response(response.status, headers=response.getheaders(), content=response.read())

    try:
        with httpx.Client(base_url=f"http://{host}:{port}", transport=httpx.MockTransport(handle)) as client:
            reports = client.get("/api/reports").json()
            matched = [r for r in reports if r["run_id"] == run_id]
            assert len(matched) == 1
            assert matched[0]["source"] == "disk"
            assert matched[0]["status"] == "published"

            wb_resp = client.get(f"/runs/{run_id}/workbench")
            assert wb_resp.status_code == 200
            assert "VeriSpec" in wb_resp.text

            xlsx_resp = client.get(f"/runs/{run_id}/export/worksheets.xlsx")
            assert xlsx_resp.status_code == 200
            _assert_all_zip_xml_wellformed(xlsx_resp.content)

            docx_resp = client.get(f"/runs/{run_id}/export/report.docx")
            assert docx_resp.status_code == 200
            _assert_all_zip_xml_wellformed(docx_resp.content)

            json_resp = client.get(f"/runs/{run_id}/export/report.json")
            assert json_resp.status_code == 200
            assert json_resp.json()["run_id"] == run_id
    finally:
        srv.stop()


def test_deepseek_search_provider_mock_transport() -> None:
    """DeepSeek Search provider posts /v1/tools/search, enforces domain allowlist, and keeps full content."""
    seen_requests: list[tuple[str, str, Dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), request.headers.get("Authorization", ""), payload))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "iPhone 15 - 技术规格 (中国大陆)",
                        "url": "https://www.apple.com.cn/iphone-15/specs/",
                        "snippet": "6.1 英寸超视网膜 XDR 显示屏，4800 万像素主摄。",
                        "summary": "Apple iPhone 15 中国大陆官网规格与 5999 元首发价。",
                        "content": "# iPhone 15\n6.1 英寸 60Hz OLED，起售价 5999 元，4800 万像素主摄。",
                    },
                    {
                        "title": "非白名单自媒体传闻页",
                        "url": "https://baijiahao.baidu.com/s?id=12345",
                        "snippet": "传闻内容",
                        "content": "应被域名白名单拦截",
                    },
                ]
            },
        )

    searcher = AuthoritativeSourceSearcher(
        transport=httpx.MockTransport(handler),
        search_provider="deepseek",
        deepseek_api_key="ds-test-key-123",
        deepseek_base_url="https://api.deepseek.com",
    )
    assert searcher.resolve_provider() == "deepseek"
    hits = searcher.search(["Apple iPhone 15"], rewritten_prompt="对比 iPhone 15 屏幕与影像")

    assert len(seen_requests) >= 1
    req_url, auth_hdr, req_body = seen_requests[0]
    assert req_url == "https://api.deepseek.com/v1/tools/search"
    assert auth_hdr == "Bearer ds-test-key-123"
    assert req_body["need_content"] is True
    assert "ori_question" in req_body

    urls = [h.url for h in hits]
    assert "https://www.apple.com.cn/iphone-15/specs/" in urls
    assert all("baijiahao.baidu.com" not in u for u in urls)
    apple_hit = next(h for h in hits if "apple.com.cn" in h.url)
    assert "5999 元" in (apple_hit.snapshot_text or "")


def test_assign_scenario_candidate_skus_deduplicates_brand_prefix() -> None:
    """Suffix-equivalent SKUs like 'iPhone 16' and 'Apple iPhone 16' merge without colliding distinct models."""
    rows = assign_scenario_candidate_skus(
        "feature_launch",
        ["iPhone 16", "Apple iPhone 16", "Huawei Mate 70", "Xiaomi 15 Pro"],
        "iPhone 16",
    )
    names = [r["sku_name"] for r in rows]
    assert names == ["Apple iPhone 16", "Huawei Mate 70", "Xiaomi 15 Pro"]
    assert rows[0]["role"] == "同价位直接对照" or "对照" in rows[0]["role"]

    distinct_rows = assign_scenario_candidate_skus(
        "feature_launch",
        ["Xiaomi 15", "iPhone 15"],
        "Xiaomi 15",
    )
    assert [r["sku_name"] for r in distinct_rows] == ["Xiaomi 15", "iPhone 15"]


def test_clarification_options_dynamic_no_phonea_and_chinese_scenario_mapping(tmp_path: Path) -> None:
    """Clarification options dynamically surface mentioned SKUs, omit PhoneA, and accept Chinese scenario labels."""

    class _MockLLM(StructuredLLMClient):
        def __init__(self) -> None:
            super().__init__(LLMConfig(provider="auto"))

        @property
        def active_provider(self) -> Optional[str]:
            return "mock"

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
                "our_product": None,
                "scenario": None,
                "core_decision": "评估屏幕、电池与重负载口碑",
                "target_market": "中国大陆 5000-6000 元",
                "target_users": "旗舰换机用户",
                "audience": "产品评审会",
                "candidate_skus": ["Apple iPhone 16", "Huawei Mate 70", "Xiaomi 15 Pro"],
                "focus_metrics": ["120Hz LTPO", "官方首发价差"],
                "constraints": [],
                "rewritten_prompt": "",
                "needs_clarification": True,
                "clarification_reason": "请确认基准机型与业务场景",
                "clarification_questions": [
                    {
                        "field": "our_product",
                        "question": "请指定基准机型（our_product）",
                        "options": ["Xiaomi 15", "PhoneA"],
                        "allow_custom": True,
                    },
                    {
                        "field": "scenario",
                        "question": "请选择业务场景",
                        "options": [
                            "特性上市评估（对比卖点普及度、价差与体验落差）",
                            "新机立项策划（对标配置梯度与机会点）",
                            "上市后复盘（排查口碑问题与价格防线）",
                        ],
                        "allow_custom": False,
                    },
                ],
                "confidence": 0.6,
            }

    res = recognize_and_rewrite_intent(
        "对比 Apple iPhone 16、Huawei Mate 70 和 Xiaomi 15 Pro",
        llm_client=_MockLLM(),
    )
    our_q = next(q for q in res.clarification_questions if q.field == "our_product")
    assert our_q.options == ["Apple iPhone 16", "Huawei Mate 70", "Xiaomi 15 Pro"]
    assert all("phonea" not in opt.lower() for opt in our_q.options)

    ans1 = apply_clarification_answers(
        res,
        {
            "our_product": "Apple iPhone 16",
            "scenario": "特性上市评估（对比卖点普及度、价差与体验落差）",
        },
    )
    assert ans1.scenario == "feature_launch"
    ans2 = apply_clarification_answers(res, {"scenario": "新机立项策划（对标配置梯度与机会点）"})
    assert ans2.scenario == "new_product_pitch"
    ans3 = apply_clarification_answers(res, {"scenario": "上市后复盘（排查口碑问题与价格防线）"})
    assert ans3.scenario == "post_launch_review"

    env = create_env_backend("no_phonea_graph_01", runs_root=tmp_path, env_backend="local")
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver, llm_client=_MockLLM())
        cfg = {"configurable": {"thread_id": "no_phonea_graph_01"}}
        s1 = graph.invoke(
            {
                "run_id": "no_phonea_graph_01",
                "runs_root": str(tmp_path),
                "env_backend": "local",
                "raw_request": "对比 Apple iPhone 16、Huawei Mate 70 和 Xiaomi 15 Pro",
            },
            config=cfg,
        )
        intr = s1["__interrupt__"][0].value
        assert intr["type"] == "intent_clarification"
        q_our = next(q for q in intr["questions"] if q["field"] == "our_product")
        assert q_our["options"] == ["Apple iPhone 16", "Huawei Mate 70", "Xiaomi 15 Pro"]
        assert all("phonea" not in str(opt).lower() for opt in q_our["options"])
    finally:
        conn.close()
