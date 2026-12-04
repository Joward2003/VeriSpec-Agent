"""P3 tests: offline interactive audit-trail round-trip, online protocol adapter, G0-G3 eval, and demo bundle."""

from __future__ import annotations

import hashlib
import json
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from langgraph.types import Command
from langgraph_sdk.client import SyncLangGraphClient

from core.db import RunDatabase
from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from eval.run_ablation import (
    format_ablation_markdown,
    load_gold_dataset,
    run_ablation_suite,
)
from scripts.run_full_pipeline import export_public_demo_bundle, run_import_audit_trail
from workbench.exporter import import_audit_trail_and_publish
from workbench.protocol_adapter import LangGraphProtocolAdapter
from workbench.server import WorkbenchServer, WorkflowSessionManager


def _prepare_draft_run(tmp_path: Path, run_id: str) -> tuple[Path, dict]:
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
                "raw_request": "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑",
                "brief": {
                    "our_product": "Xiaomi 15",
                    "scenario": "feature_launch",
                    "core_decision": "评估 120Hz LTPO 与重负载温控验收",
                    "constraints": ["CONFIDENTIAL_P3_CONSTRAINT_7788"],
                    "audience": "内部绝密立项评审会",
                },
            },
            config=cfg,
        )
        assert s1["__interrupt__"][0].value["type"] == "plan_approval"
        s2 = graph.invoke(Command(resume={"approved": True}), config=cfg)
        assert s2["__interrupt__"][0].value["type"] == "human_review"
        draft_path = Path(s2["draft_report_path"])
        return tmp_path / run_id, json.loads(draft_path.read_text(encoding="utf-8"))
    finally:
        conn.close()


def test_offline_workbench_html_contains_interactive_l3_controls_and_real_l1_l2(tmp_path: Path) -> None:
    """Offline draft HTML must reflect real L1/L2 VerificationStatus fields and interactive L3 controls."""
    run_dir, _ = _prepare_draft_run(tmp_path, "p3_html_ui")
    html_text = (run_dir / "exports" / "draft_workbench_v1.html").read_text(encoding="utf-8")
    assert "ver.source_exists && ver.quote_exact_match" in html_text
    assert "ver.semantic_support" in html_text
    assert "doc.defaultView" in html_text
    assert "win.CSS.highlights.set" in html_text
    assert "new win.Highlight" in html_text
    assert "export-audit-trail-btn" in html_text
    assert "buildCurrentAuditTrail" in html_text
    assert "refreshRecommendations" in html_text
    assert "revision_requested" in html_text


def test_import_audit_trail_selects_highest_numeric_draft_version_v10_over_v9(tmp_path: Path) -> None:
    """When draft_report_v9.json and draft_report_v10.json coexist, v10 must be selected as latest."""
    run_dir, draft_v1 = _prepare_draft_run(tmp_path, "p3_v9_v10")
    draft_v9 = {**draft_v1, "report_version": 9}
    draft_v10 = {**draft_v1, "report_version": 10}
    raw_v9 = json.dumps(draft_v9, ensure_ascii=False, sort_keys=True, indent=2)
    raw_v10 = json.dumps(draft_v10, ensure_ascii=False, sort_keys=True, indent=2)
    (run_dir / "exports" / "draft_report_v9.json").write_text(raw_v9, encoding="utf-8")
    (run_dir / "exports" / "draft_report_v10.json").write_text(raw_v10, encoding="utf-8")

    sha_v9 = hashlib.sha256(raw_v9.encode("utf-8")).hexdigest()
    sha_v10 = hashlib.sha256(raw_v10.encode("utf-8")).hexdigest()

    decisions = [
        {"claim_id": c["claim_id"], "claim_version": c["claim_version"], "human_review": "approved"}
        for c in draft_v1["claims"]
    ]
    v9_file = tmp_path / "audit_v9.json"
    v9_file.write_text(
        json.dumps(
            {
                "run_id": "p3_v9_v10",
                "plan_version": 1,
                "report_version": 9,
                "report_content_sha256": sha_v9,
                "export_mode": "internal_review",
                "reviewer_name": "stale_v9",
                "claim_decisions": decisions,
            }
        ),
        encoding="utf-8",
    )
    v10_file = tmp_path / "audit_v10.json"
    v10_file.write_text(
        json.dumps(
            {
                "run_id": "p3_v9_v10",
                "plan_version": 1,
                "report_version": 10,
                "report_content_sha256": sha_v10,
                "export_mode": "internal_review",
                "reviewer_name": "latest_v10",
                "claim_decisions": decisions,
            }
        ),
        encoding="utf-8",
    )

    # Stale v9 review must be rejected when v10 exists!
    assert run_import_audit_trail(run_dir, v9_file) == 1
    assert not (run_dir / "exports" / "published_report_v9.json").exists()

    # Valid v10 review must succeed and write published_report_v10.json!
    assert run_import_audit_trail(run_dir, v10_file) == 0
    assert (run_dir / "exports" / "published_report_v10.json").is_file()


def test_offline_audit_trail_round_trip_rejects_stale_and_cascades_rejection(tmp_path: Path) -> None:
    """import_audit_trail_and_publish enforces SHA-256 binding, cascade gates, and external_demo redaction."""
    run_dir, draft = _prepare_draft_run(tmp_path, "p3_roundtrip")
    env = create_env_backend("p3_roundtrip", runs_root=tmp_path, env_backend="local")
    db = RunDatabase(env)
    draft_raw = (run_dir / "exports" / "draft_report_v1.json").read_text(encoding="utf-8")
    real_sha = hashlib.sha256(draft_raw.encode("utf-8")).hexdigest()

    # 1. Stale SHA must be rejected without writing published_report_v1.json
    stale_res = import_audit_trail_and_publish(
        env,
        db,
        audit_trail_payload={
            "run_id": "p3_roundtrip",
            "plan_version": 1,
            "report_version": 1,
            "report_content_sha256": "0000stale0000",
            "export_mode": "internal_review",
            "reviewer_name": "stale_user",
            "claim_decisions": [],
        },
        draft_payload=draft,
        expected_report_sha256=real_sha,
    )
    assert stale_res["published"] is False
    assert "mismatch" in stale_res["publish_rejected_reason"]
    assert not (run_dir / "exports" / "published_report_v1.json").exists()

    # 2. Rejecting claim_001 blocks dependent rec_001 via cascading gate
    reject_trail = {
        "run_id": "p3_roundtrip",
        "plan_version": 1,
        "report_version": 1,
        "report_content_sha256": real_sha,
        "export_mode": "internal_review",
        "reviewer_name": "lead_pm",
        "reviewed_at": "2026-12-04T06:00:00Z",
        "claim_decisions": [
            {
                "claim_id": c["claim_id"],
                "claim_version": c["claim_version"],
                "human_review": "rejected" if c["claim_id"] == "claim_001" else "approved",
                "reviewer_comment": "need more proof" if c["claim_id"] == "claim_001" else "ok",
            }
            for c in draft["claims"]
        ],
    }
    cascade_res = import_audit_trail_and_publish(
        env,
        db,
        audit_trail_payload=reject_trail,
        draft_payload=draft,
        expected_report_sha256=real_sha,
    )
    assert cascade_res["published"] is True
    assert "claim_001" in cascade_res["excluded_claim_ids"]
    assert cascade_res["published_recommendation_ids"] == []

    # 3. All approved with external_demo via CLI importer scrubs confidential constraints & audience
    approve_file = tmp_path / "audit_ok.json"
    approve_trail = {
        **reject_trail,
        "export_mode": "external_demo",
        "claim_decisions": [
            {
                "claim_id": c["claim_id"],
                "claim_version": c["claim_version"],
                "human_review": "approved",
                "reviewer_comment": "approved offline",
            }
            for c in draft["claims"]
        ],
    }
    approve_file.write_text(json.dumps(approve_trail, ensure_ascii=False), encoding="utf-8")
    assert run_import_audit_trail(run_dir, approve_file) == 0

    pub_json = (run_dir / "exports" / "published_report_v1.json").read_text(encoding="utf-8")
    pub_html = (run_dir / "exports" / "published_workbench_v1.html").read_text(encoding="utf-8")
    assert "CONFIDENTIAL_P3_CONSTRAINT_7788" not in pub_json
    assert "内部绝密立项评审会" not in pub_json
    assert "CONFIDENTIAL_P3_CONSTRAINT_7788" not in pub_html
    assert "内部绝密立项评审会" not in pub_html


def test_online_protocol_adapter_and_http_protocol_routes(tmp_path: Path) -> None:
    """LangGraphProtocolAdapter supports create, stream, get_state, and submit_audit_trail."""
    adapter = LangGraphProtocolAdapter(runs_root=tmp_path, env_backend="local")
    try:
        snap1 = adapter.create_thread(
            "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑",
            thread_id="proto_t1",
        )
        assert snap1.status == "interrupted"
        assert snap1.interrupt_type == "plan_approval"

        events = adapter.stream_thread("proto_t1", {"approved": True})
        assert events[-1].event == "end"
        assert any(ev.event == "interrupt" and ev.data.get("type") == "human_review" for ev in events)

        snap2 = adapter.get_thread_state("proto_t1")
        assert snap2.status == "interrupted"
        assert snap2.interrupt_type == "human_review"
        sha = snap2.report_content_sha256 or ""
        claim_ids = list((snap2.interrupt_payload or {}).get("claim_ids") or [])
        assert sha and claim_ids

        # Stale SHA submission returns rejected status
        rejected = adapter.submit_audit_trail(
            "proto_t1",
            {
                "run_id": "proto_t1",
                "plan_version": 1,
                "report_version": 1,
                "report_content_sha256": "wrong_sha",
                "export_mode": "internal_review",
                "claim_decisions": [],
            },
        )
        assert rejected.status == "rejected"
        assert "mismatch" in (rejected.publish_rejected_reason or "")
    finally:
        adapter.close()

    # Fresh thread through HTTP protocol server routes (mock socket via BytesIO per conftest.py)
    mgr = WorkflowSessionManager(runs_root=str(tmp_path), env_backend="local")
    srv = WorkbenchServer(mgr)
    with patch("workbench.server.ThreadingHTTPServer", autospec=True) as server_factory:
        server = server_factory.return_value
        server.server_address = ("workbench.test", 8765)
        host, port = srv.start(background=False)
        handler = server_factory.call_args.args[1]

    def _handle(request: httpx.Request) -> httpx.Response:
        headers = b"".join(k + b": " + v + b"\r\n" for k, v in request.headers.raw)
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

    try:
        with httpx.Client(base_url=f"http://{host}:{port}", transport=httpx.MockTransport(_handle)) as client:
            start = client.post(
                "/api/start",
                json={
                    "raw_request": "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO 和首发价差"
                },
            ).json()
            rid = start["run_id"]
            client.post("/api/resume", json={"run_id": rid, "resume": {"approved": True}}).raise_for_status()

            proto_state = client.get(f"/api/protocol/threads/{rid}/state").json()
            assert proto_state["interrupt"]["type"] == "human_review"
            cids = proto_state["interrupt"]["claim_ids"]

            done = client.post(
                f"/api/protocol/threads/{rid}/audit-trail",
                json={
                    "run_id": rid,
                    "plan_version": 1,
                    "report_version": proto_state["report_version"],
                    "report_content_sha256": proto_state["report_content_sha256"],
                    "export_mode": "internal_review",
                    "reviewer_name": "proto_http",
                    "claim_decisions": [
                        {"claim_id": cid, "human_review": "approved", "reviewer_comment": "pass"}
                        for cid in cids
                    ],
                },
            ).json()
            assert done["status"] == "completed"
            assert Path(done["published_workbench_path"]).is_file()

            # Standard LangGraph SDK HTTP routes: /assistants/search, /threads, /runs/wait, /state, /runs/stream
            sdk = SyncLangGraphClient(
                httpx.Client(base_url=f"http://{host}:{port}", transport=httpx.MockTransport(_handle))
            )
            assistants = sdk.assistants.search()
            assert assistants and assistants[0]["graph_id"] == "specaudit"

            thread = sdk.threads.create(thread_id="sdk_t_001", if_exists="do_nothing")
            assert thread["thread_id"] == "sdk_t_001"
            assert thread["status"] == "idle"

            wait1 = sdk.runs.wait(
                thread_id="sdk_t_001",
                assistant_id="specaudit",
                input={
                    "raw_request": "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO 和首发价差"
                },
            )
            assert wait1["__interrupt__"][0]["value"]["type"] == "plan_approval"

            st1 = sdk.threads.get_state("sdk_t_001")
            assert st1["tasks"][0]["interrupts"][0]["value"]["type"] == "plan_approval"
            assert sdk.threads.get("sdk_t_001")["status"] == "interrupted"

            stream_chunks = list(
                sdk.runs.stream(
                    thread_id="sdk_t_001",
                    assistant_id="specaudit",
                    command={"resume": {"approved": True}},
                    stream_mode="values",
                )
            )
            assert any(part.event == "values" for part in stream_chunks)
            st2 = sdk.threads.get_state("sdk_t_001")
            assert st2["tasks"][0]["interrupts"][0]["value"]["type"] == "human_review"
    finally:
        srv.stop()


def test_frozen_eval_dataset_and_ablation_runner(tmp_path: Path) -> None:
    """G0->G3 ablation runs real checks across all 4 groups, shows G3 > G2 > G1 > G0, and stays honest on pilot timing."""
    ds = load_gold_dataset()
    assert len(ds["scenarios"]) == 3
    assert len(ds["stress_cases"]) == 8

    report = run_ablation_suite(work_root=tmp_path)
    groups = {g["group"]: g for g in report["groups"]}
    assert set(groups.keys()) == {"G0", "G1", "G2", "G3"}

    # Every group including G0 must actually execute (elapsed_ms > 0)
    for gname, g in groups.items():
        assert g["elapsed_ms"] > 0, gname
        assert g["post_human"]["human_pilot_status"] == "pending_live_pilot"
        assert g["post_human"]["avg_review_seconds_per_claim"] is None

    # Measurable progression G0 -> G1 -> G2 -> G3
    assert groups["G0"]["pre_human"]["false_negatives"]["leaked"] > groups["G1"]["pre_human"]["false_negatives"]["leaked"]
    assert groups["G1"]["pre_human"]["false_negatives"]["leaked"] > groups["G2"]["pre_human"]["false_negatives"]["leaked"]
    assert groups["G2"]["pre_human"]["business_question_coverage"]["rate"] > groups["G1"]["pre_human"]["business_question_coverage"]["rate"]
    assert groups["G2"]["pre_human"]["in_scope_clues_resolved"]["resolved"] == 0
    assert groups["G3"]["pre_human"]["in_scope_clues_resolved"]["resolved"] == 1
    assert groups["G3"]["pre_human"]["false_negatives"]["leaked"] == 0
    assert groups["G3"]["pre_human"]["business_question_coverage"]["rate"] == 1.0
    assert groups["G3"]["post_human"]["delivery_accuracy"]["rate"] == 1.0

    for cat, stats in report["stress_probes"].items():
        assert stats["injected"] >= 1, cat
        assert stats["leaked"] == 0, cat

    md = format_ablation_markdown(report)
    assert "G0→G3" in md
    assert "待人工试点实测" in md
    assert "prompt_injection_in_reviews" in md


def test_demo_bundle_public_html_exists_and_clean(tmp_path: Path) -> None:
    """demo_bundle/demo_audit_report.html is valid offline external_demo HTML with zero internal leaks."""
    bundle_path = Path(__file__).resolve().parent.parent / "demo_bundle" / "demo_audit_report.html"
    assert bundle_path.is_file()
    html_text = bundle_path.read_text(encoding="utf-8")
    assert 'iframe id="snapshot-frame"' in html_text
    assert "win.CSS.highlights.set" in html_text
    assert "external_demo" in html_text
    assert "internal_only" not in html_text

    # Also verify CLI generator helper writes cleanly to custom target
    out_file = tmp_path / "custom_demo.html"
    assert export_public_demo_bundle(out_file) == 0
    assert out_file.is_file()
