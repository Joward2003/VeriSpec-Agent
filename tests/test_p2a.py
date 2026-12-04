"""P2a tests: VOC hybrid RAG, strict denominator scope, L2 Auditor, plan-bound supplementation, and isolated runtimes."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import pytest
from langgraph.types import Command

from core.auditor_subagent import IndependentAuditorSubagent
from core.calculator import compute_voc_mention_rate
from core.collector import ingest_html_snapshot
from core.db import RunDatabase
from core.env import (
    ContainerRuntimeUnavailableError,
    ContainerSandboxEnv,
    LocalIsolatedEnv,
    ProcessSandboxEnv,
    SandboxSecurityError,
)
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.rag import LocalHybridVocIndex
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    CalculationWorksheet,
    EvidenceSpan,
    ResearchBrief,
    ResearchPlan,
)
from core.verifier import is_claim_exportable
from scripts.run_p1_e2e import default_p1_source_targets
from scripts.run_p2a_demo import run_p2a_demo


def test_voc_hybrid_rag_dedup_filters_and_counterexamples(tmp_path: Path) -> None:
    env = LocalIsolatedEnv("p2a_rag", runs_root=tmp_path)
    db = RunDatabase(env)

    ingest_html_snapshot(
        env,
        db,
        evidence_id="rev_001",
        raw_html=(
            "<p>[author:u1] 开启 120Hz 高刷玩游戏 30 分钟机身发热掉帧。</p>"
            "<p>[author:u1] 开启 120Hz 高刷玩游戏 30 分钟机身发热掉帧。</p>"
            "<p>[author:u2] 包装完好，快递很快。</p>"
        ),
        source_type="ecommerce_review",
        sku_name="CN_PhoneA_12_256",
        original_url="https://example.invalid/rev1",
        sensitivity="public",
        channel="jd_mall",
        published_at="2026-11-05",
    )
    ingest_html_snapshot(
        env,
        db,
        evidence_id="rev_002",
        raw_html="<p>[author:u3] 开启 120Hz 高刷玩游戏帧率稳定流畅，机身不烫。</p>",
        source_type="ecommerce_review",
        sku_name="CN_PhoneA_12_256",
        original_url="https://example.invalid/rev2",
        sensitivity="public",
        channel="jd_mall",
        published_at="2026-11-10",
    )
    ingest_html_snapshot(
        env,
        db,
        evidence_id="rev_int",
        raw_html="<p>[author:staff1] 内部摸底高刷游戏发热严重。</p>",
        source_type="community_post",
        sku_name="CN_PhoneA_12_256",
        original_url="internal://voc/staff1",
        sensitivity="internal_only",
        channel="internal_forum",
        published_at="2026-11-12",
    )

    idx = LocalHybridVocIndex(env)
    chunks = idx.index_evidence_records(db)
    assert len(chunks) == 5

    hits = idx.search(
        "高刷 发热 掉帧",
        allowed_sensitivities=("public", "licensed"),
        platforms=("jd_mall",),
    )
    assert hits
    assert hits[0].chunk.evidence_id == "rev_001"
    assert "发热掉帧" in hits[0].chunk.text
    assert all(h.chunk.evidence_id != "rev_int" for h in hits)

    stats = idx.compute_denominator_stats(
        scenario_terms=("120hz", "高刷", "游戏"),
        phenomenon_terms=("发热", "掉帧"),
        platforms=("jd_mall",),
        published_after="2026-11-01",
        published_before="2026-11-30",
        allowed_sensitivities=("public", "licensed"),
    )
    assert stats.raw_total == 4
    assert stats.deduped_valid_total == 3
    assert stats.matched_count == 1
    assert stats.matched_evidence_ids == ["rev_001"]

    ce = idx.search_counterexamples(
        scenario_terms=("120hz", "高刷", "游戏"),
        allowed_sensitivities=("public", "licensed"),
    )
    assert len(ce) == 1
    assert ce[0].chunk.evidence_id == "rev_002"


def test_auditor_subagent_catches_script_cheating_and_semantic_flaws(tmp_path: Path) -> None:
    env = LocalIsolatedEnv("p2a_aud", runs_root=tmp_path)
    db = RunDatabase(env)

    ingest_html_snapshot(
        env,
        db,
        evidence_id="src_001",
        raw_html="<p>PhoneA 12+256G 官方首发价 3999 元。</p>",
        source_type="official_spec",
        sku_name="CN_PhoneA_12_256",
        original_url="https://example.invalid/a1",
        sensitivity="public",
    )
    ingest_html_snapshot(
        env,
        db,
        evidence_id="src_002",
        raw_html="<p>PhoneA 16+512G 官方首发价 4499 元。</p>",
        source_type="official_spec",
        sku_name="CN_PhoneA_16_512",
        original_url="https://example.invalid/a2",
        sensitivity="public",
    )
    ingest_html_snapshot(
        env,
        db,
        evidence_id="src_rev",
        raw_html="<p>[author:u1] 开启 120Hz 高刷玩游戏 30 分钟后机身发热掉帧。</p>",
        source_type="ecommerce_review",
        sku_name="CN_PhoneA_12_256",
        original_url="https://example.invalid/rev",
        sensitivity="public",
    )

    auditor = IndependentAuditorSubagent(env, db)
    cond = {"region": "CN", "channel": "official_store", "price_type": "launch", "date": "2026-11-01"}

    cheat_ws = CalculationWorksheet(
        worksheet_id="ws_cheat",
        metric_name="sku_price_diff_cny",
        comparable_conditions=cond,
        formula="b - a",
        unit="CNY",
        input_records=[
            {"sku_name": "A1", "field": "price_cny", "value": 3999, "evidence_id": "src_001"},
            {"sku_name": "A2", "field": "price_cny", "value": 4499, "evidence_id": "src_002"},
        ],
        result=500,
        script_source="assert True\n",
        script_exit_code=0,
        canonical_statement="版本总价差为 500 元",
    )
    db.save_worksheet(cheat_ws)
    c_cheat = AuditableClaim(
        claim_id="c_cheat",
        sub_question_id="sq_price",
        claim_type="metric",
        claim_text="版本总价差为 500 元。",
        business_impact="定价",
        worksheet_id="ws_cheat",
        evidence_spans=[
            EvidenceSpan(evidence_id="src_001", exact_quote="PhoneA 12+256G 官方首发价 3999 元。", dom_locator="p")
        ],
    )
    v_cheat = auditor.audit_claim(c_cheat, sample_size=3, comparable_conditions=cond)
    assert v_cheat.semantic_support == "unsupported"
    assert v_cheat.script_audit_passed is False

    bad_math_ws = cheat_ws.model_copy(
        update={
            "worksheet_id": "ws_bad_math",
            "result": 999,
            "script_source": "diff = 4499 - 3999\nprint(diff)\n",
            "canonical_statement": "版本总价差为 999 元",
        }
    )
    db.save_worksheet(bad_math_ws)
    c_bad_math = c_cheat.model_copy(
        update={"claim_id": "c_bad_math", "claim_text": "版本总价差为 999 元。", "worksheet_id": "ws_bad_math"}
    )
    v_math = auditor.audit_claim(c_bad_math, sample_size=3, comparable_conditions=cond)
    assert v_math.semantic_support == "unsupported"
    assert v_math.script_audit_passed is False

    c_over = AuditableClaim(
        claim_id="c_over",
        sub_question_id="sq_gap",
        claim_type="inference",
        claim_text="全行业所有手机开启 120Hz 高刷都会严重发热。",
        business_impact="b",
        evidence_spans=[
            EvidenceSpan(
                evidence_id="src_rev",
                exact_quote="开启 120Hz 高刷玩游戏 30 分钟后机身发热掉帧。",
                dom_locator="p",
            )
        ],
    )
    assert auditor.audit_claim(c_over, sample_size=3, comparable_conditions=cond).semantic_support == "unsupported"

    c_bom = c_over.model_copy(
        update={"claim_id": "c_bom", "sub_question_id": "sq_spec", "claim_text": "反推屏幕 BOM成本约为 650 元。"}
    )
    assert auditor.audit_claim(c_bom, sample_size=3, comparable_conditions=cond).semantic_support == "unsupported"


def test_l1_failure_skips_l2_auditor_and_l2_triggers_local_rewrite(tmp_path: Path) -> None:
    run_id = "p2a_l1_l2_gate"
    env = LocalIsolatedEnv(run_id, runs_root=tmp_path)
    cfg = {"configurable": {"thread_id": run_id}}
    l2_calls: List[str] = []

    def _spy_auditor_llm(prompt: str, tools: Any) -> Dict[str, Any]:
        assert tools is None
        l2_calls.append(prompt)
        if "全行业所有机型" in prompt:
            return {
                "claim_id": "claim_004",
                "semantic_support": "unsupported",
                "comparison_consistent": False,
                "counterexample_checked": True,
                "audit_notes": "样本仅 3 款，禁止全行业外推，请收窄为样本内对比。",
                "required_fix": "收窄表述为本次对比的样本内对比。",
            }
        return {
            "claim_id": "claim_001",
            "semantic_support": "supported",
            "comparison_consistent": True,
            "counterexample_checked": True,
            "audit_notes": "通过",
            "required_fix": None,
        }

    def _synth_with_l2_defect(
        brief: ResearchBrief,
        plan: ResearchPlan,
        db: RunDatabase,
        env_in: LocalIsolatedEnv,
        failed_ids: List[str],
    ) -> Tuple[List[AuditableClaim], List[ActionRecommendation]]:
        spec_rec = db.get_evidence("src_001")
        rev_rec = db.get_evidence("src_005")
        assert spec_rec is not None and rev_rec is not None
        spec_line = env_in.read_text(spec_rec.plain_text_path).splitlines()[0]
        rev_line = env_in.read_text(rev_rec.plain_text_path).splitlines()[0]

        if not failed_ids:
            return (
                [
                    AuditableClaim(
                        claim_id="claim_001",
                        sub_question_id="sq_spec",
                        claim_type="fact",
                        claim_text="伪造参数 9999 元",
                        business_impact="基准",
                        evidence_spans=[
                            EvidenceSpan(evidence_id="src_001", exact_quote="不存在的引文", dom_locator="p")
                        ],
                    ),
                    AuditableClaim(
                        claim_id="claim_004",
                        sub_question_id="sq_gap",
                        claim_type="inference",
                        claim_text="全行业所有机型开启高刷玩游戏均严重掉帧。",
                        business_impact="落差",
                        evidence_spans=[
                            EvidenceSpan(evidence_id="src_005", exact_quote=rev_line, dom_locator="p")
                        ],
                    ),
                ],
                [],
            )

        c1 = db.get_claim("claim_001")
        c4 = db.get_claim("claim_004")
        assert c1 is not None and c4 is not None
        c1_fix = c1.model_copy(deep=True)
        c1_fix.claim_text = f"对照事实：{spec_line}"
        c1_fix.evidence_spans[0].exact_quote = spec_line

        c4_fix = c4.model_copy(deep=True)
        c4_fix.claim_text = "本次对比样本内，单条用户反馈提示开启 120Hz 高刷玩游戏存在发热掉帧风险。"
        c4_fix.limitations_and_counterexamples = ["仅单条例证，尚缺有效评论分母。"]
        return [c1_fix, c4_fix], []

    saver, conn = create_sqlite_checkpointer(env)
    try:
        g = build_specaudit_graph(
            checkpointer=saver,
            synthesizer_fn=_synth_with_l2_defect,
            auditor_llm_callable=_spy_auditor_llm,
            use_sandbox_script_check=False,
        )
        g.invoke(
            {
                "run_id": run_id,
                "runs_root": str(tmp_path),
                "brief": {
                    "our_product": "本品 Nova-X",
                    "scenario": "feature_launch",
                    "core_decision": "L1拦截L2触发验证",
                },
                "source_targets": default_p1_source_targets(),
            },
            config=cfg,
        )
        state = g.invoke(Command(resume={"approved": True}), config=cfg)
        assert state["failed_claim_ids"] == []
        assert len(l2_calls) == 3
        assert all("伪造参数" not in p for p in l2_calls)
    finally:
        conn.close()


@pytest.mark.parametrize("domain_config", [{}, {"allowed_domains": ["example.invalid"]}])
def test_unlabeled_out_of_scope_clues_are_blocked_and_escalated(tmp_path: Path, domain_config: dict) -> None:
    """Acceptance ①: omitting 'scope' (or claiming in_scope) on an unselected EU SKU,
    unconfirmed sub-question, or unauthorized domain MUST escalate to scope_expansion_requests
    and MUST NOT collect the target."""
    run_id = "p2a_unlabeled_eu"
    env = LocalIsolatedEnv(run_id, runs_root=tmp_path)
    cfg = {"configurable": {"thread_id": run_id}}
    saver, conn = create_sqlite_checkpointer(env)
    try:
        g = build_specaudit_graph(checkpointer=saver, use_sandbox_script_check=False)
        g.invoke(
            {
                "run_id": run_id,
                "runs_root": str(tmp_path),
                "brief": {
                    "our_product": "本品 Nova-X",
                    "scenario": "feature_launch",
                    "target_market": "CN 3500-4500 元价位段",
                    "core_decision": "补证范围核验",
                },
                "source_targets": default_p1_source_targets(),
                **domain_config,
                "pending_clues": [
                    # 1. Omits 'scope' entirely, submits unselected European SKU!
                    {
                        "clue_id": "eu_unlabeled",
                        "sub_question_id": "sq_gap",
                        "description": "补充欧洲市场 EU_PhoneA_12_256 评论",
                        "supplemental_targets": [
                            {
                                "evidence_id": "src_eu_001",
                                "source_type": "ecommerce_review",
                                "sku_name": "EU_PhoneA_12_256",
                                "original_url": "https://example.invalid/eu/phone-a",
                                "sensitivity": "public",
                                "raw_html": "<p>EU review text</p>",
                            }
                        ],
                    },
                    # 2. Explicitly claims scope='in_scope', but targets an unapproved domain!
                    {
                        "clue_id": "bad_domain_clue",
                        "sub_question_id": "sq_gap",
                        "scope": "in_scope",
                        "description": "抓取未授权第三方付费站点",
                        "supplemental_targets": [
                            {
                                "evidence_id": "src_unauth_002",
                                "source_type": "ecommerce_review",
                                "sku_name": "CN_PhoneA_12_256",
                                "original_url": "https://unauthorized.example/paywall",
                                "sensitivity": "public",
                                "raw_html": "<p>Paywalled review</p>",
                            }
                        ],
                    },
                    # 3. Targets an unconfirmed sub-question!
                    {
                        "clue_id": "bad_subq_clue",
                        "sub_question_id": "sq_unapproved_camera",
                        "description": "擅自新增影像子问题补证",
                        "supplemental_targets": [],
                    },
                ],
            },
            config=cfg,
        )
        s2 = g.invoke(Command(resume={"approved": True}), config=cfg)

        db = RunDatabase(env)
        # Neither out-of-scope target may enter SQLite or workspace snapshots!
        assert db.get_evidence("src_eu_001") is None
        assert db.get_evidence("src_unauth_002") is None
        assert not env.resolve_path("snapshots/src_eu_001.html").exists()

        reqs = s2["scope_expansion_requests"]
        assert {r["clue_id"] for r in reqs} == {
            "eu_unlabeled",
            "bad_domain_clue",
            "bad_subq_clue",
        }
        assert s2["supplementation_counts"] == {}
        assert any(
            c["change_type"] == "scope_expansion_requested" for c in s2["plan_change_log"]
        )
    finally:
        conn.close()


def test_voc_denominator_strictly_enforces_platform_window_and_sku_scope(tmp_path: Path) -> None:
    """Acceptance ②: jd_mall first-month mention rate must exclude coolapk community posts,
    out-of-window December reviews, and other-SKU reviews from BOTH numerator and denominator."""
    final = run_p2a_demo(runs_root=tmp_path, run_id="p2a_strict_denom", env_backend="sandbox")
    assert Path(final["published_report_path"]).exists()

    draft = json.loads(
        (tmp_path / "p2a_strict_denom" / "exports" / "draft_report_v1.json").read_text(
            encoding="utf-8"
        )
    )

    # 1 in-scope clue (src_011 coolapk) succeeded; 1 unlabeled EU SKU clue was escalated!
    assert draft["supplementation_counts"] == {"sq_gap": 1}
    assert [r["clue_id"] for r in draft["scope_expansion_requests"]] == ["clue_unlabeled_eu"]
    assert not (tmp_path / "p2a_strict_denom" / "snapshots" / "src_eu_99.html").exists()

    ws_map = {w["worksheet_id"]: w for w in draft["worksheets"]}
    ws_voc = ws_map["ws_voc_rate"]
    # Only the 5 deduplicated jd_mall Nov reviews for CN_PhoneA_12_256 belong in the denominator!
    # Excluded: src_011 (coolapk), src_012 (2026-12-20 out-of-window), src_013 (CN_PhoneB_12_256).
    assert ws_voc["denominator"] == 5
    assert ws_voc["result"] == 40.0
    assert ws_voc["input_records"][0]["evidence_ids"] == ["src_005", "src_007"]
    assert ws_voc["comparable_conditions"]["platform"] == "jd_mall"
    assert ws_voc["comparable_conditions"]["published_after"] == "2026-11-01"
    assert ws_voc["comparable_conditions"]["published_before"] == "2026-11-30"
    assert ws_voc["comparable_conditions"]["sku_scope"] == "CN_PhoneA_12_256"

    # Meanwhile coolapk counterexample (src_011) is cited qualitatively with explicit platform tag.
    claims = {c["claim_id"]: c for c in draft["claims"]}
    c4 = claims["claim_004"]
    assert "40.0%（2/5）" in c4["claim_text"]
    assert any("platform=coolapk" in lim or "src_008" in lim for lim in c4["limitations_and_counterexamples"])

    # Also verify internal_only VOC worksheet is blocked in external_demo
    env_leak = LocalIsolatedEnv("p2a_voc_leak", runs_root=tmp_path)
    db_leak = RunDatabase(env_leak)
    ingest_html_snapshot(
        env_leak,
        db_leak,
        evidence_id="rev_pub_ok",
        raw_html="<p>公开评论：高刷游戏。</p>",
        source_type="ecommerce_review",
        sku_name="CN_PhoneA_12_256",
        original_url="https://example.invalid/pub_ok",
        sensitivity="public",
    )
    ingest_html_snapshot(
        env_leak,
        db_leak,
        evidence_id="rev_priv",
        raw_html="<p>内部保密评测：高刷发热掉帧。</p>",
        source_type="community_post",
        sku_name="CN_PhoneA_12_256",
        original_url="internal://voc/priv",
        sensitivity="internal_only",
    )
    ws_priv = compute_voc_mention_rate(
        "ws_voc_priv", "高刷", 1, 5, "internal", "30d", "id", ["rev_priv"]
    )
    db_leak.save_worksheet(ws_priv)
    c_priv = AuditableClaim(
        claim_id="c_priv",
        sub_question_id="sq_gap",
        claim_type="metric",
        claim_text="高刷 提及率为 20.0%（1/5）",
        business_impact="b",
        worksheet_id="ws_voc_priv",
        evidence_spans=[
            EvidenceSpan(evidence_id="rev_pub_ok", exact_quote="公开评论：高刷游戏。", dom_locator="p")
        ],
    )
    assert is_claim_exportable(c_priv, db_leak, "external_demo") is False


def test_workflow_executes_collection_and_parsing_in_isolated_sandbox_and_container(
    tmp_path: Path,
) -> None:
    """Acceptance ③: main workflow selects isolated backend ('sandbox' and 'container') and runs
    collection sanitization, parsing, and verification detached from host directories."""
    host_secret = tmp_path / "host_outside_secret.txt"
    host_secret.write_text("TOP_SECRET_HOST_FILE", encoding="utf-8")
    repo_pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"

    # 1. End-to-end workflow on live ProcessSandboxEnv (PEP-578 kernel audit hook isolation)
    run_sbx = "p2a_live_sandbox"
    env_sbx = ProcessSandboxEnv(run_sbx, runs_root=tmp_path)
    cfg_sbx = {"configurable": {"thread_id": run_sbx}}
    saver_s, conn_s = create_sqlite_checkpointer(env_sbx)
    try:
        g_s = build_specaudit_graph(checkpointer=saver_s)
        g_s.invoke(
            {
                "run_id": run_sbx,
                "runs_root": str(tmp_path),
                "env_backend": "sandbox",
                "host_probe_path": str(host_secret),
                "brief": {
                    "our_product": "本品 Nova-X",
                    "scenario": "feature_launch",
                    "core_decision": "沙箱隔离采集与解析端到端验证",
                },
                "source_targets": default_p1_source_targets(),
            },
            config=cfg_sbx,
        )
        s2_s = g_s.invoke(Command(resume={"approved": True}), config=cfg_sbx)
        iso = s2_s["isolation_meta"]
        assert iso["backend_kind"] == "sandbox"
        assert iso["worker_pid"] != os.getpid()
        assert iso["worker_cwd"] == str(env_sbx.workspace_root)
        # Prove the collector/parser worker inside ProcessSandboxEnv was blocked from reading host_secret!
        assert iso["parent_dir_blocked"] is True

        # Prove ProcessSandboxEnv also blocks reading the host repo's own pyproject.toml, writing outside, and sockets:
        env_sbx.write_text(
            "worksheets/escape_repo.py",
            f"open({str(repo_pyproject)!r}, 'r').read()\n",
        )
        escape_proc = env_sbx.run_isolated_python("worksheets/escape_repo.py")
        assert escape_proc.returncode != 0
        assert "ProcessSandboxEnv blocked host path read" in escape_proc.stderr

        env_sbx.write_text(
            "worksheets/escape_net.py",
            "import socket\nsocket.socket()\n",
        )
        net_proc = env_sbx.run_isolated_python("worksheets/escape_net.py")
        assert net_proc.returncode != 0
        assert "ProcessSandboxEnv blocked network event" in net_proc.stderr
    finally:
        conn_s.close()

    # 2. Main workflow wired to ContainerSandboxEnv:
    #    (a) Without reachable Docker daemon -> fails closed with ContainerRuntimeUnavailableError (never host fallback).
    run_no_daemon = "p2a_container_nodaemon"
    env_nd = ContainerSandboxEnv(run_no_daemon, runs_root=tmp_path)
    with pytest.raises(SandboxSecurityError):
        env_nd.container_run_args("../../etc/passwd")

    with patch("core.env.is_docker_daemon_available", autospec=True, return_value=False):
        cfg_nd = {"configurable": {"thread_id": run_no_daemon}}
        saver_nd, conn_nd = create_sqlite_checkpointer(env_nd)
        try:
            g_nd = build_specaudit_graph(checkpointer=saver_nd)
            g_nd.invoke(
                {
                    "run_id": run_no_daemon,
                    "runs_root": str(tmp_path),
                    "env_backend": "container",
                    "brief": {
                        "our_product": "本品 Nova-X",
                        "scenario": "feature_launch",
                        "core_decision": "容器守护进程缺失拒绝降级验证",
                    },
                    "source_targets": default_p1_source_targets(),
                },
                config=cfg_nd,
            )
            with pytest.raises(ContainerRuntimeUnavailableError):
                g_nd.invoke(Command(resume={"approved": True}), config=cfg_nd)
        finally:
            conn_nd.close()

    #    (b) End-to-end workflow through ContainerSandboxEnv translating /workspace mount -> isolated sandbox worker,
    #        verifying collector_node, supplementation, and SandboxRunnerSubagent all dispatch via docker args.
    recorded_docker_cmds: List[List[str]] = []
    run_ctr = "p2a_container_e2e"
    backing_sbx = ProcessSandboxEnv(run_ctr, runs_root=tmp_path)

    def _simulated_docker_daemon(
        docker_args: List[str], timeout_s: int
    ) -> subprocess.CompletedProcess[str]:
        recorded_docker_cmds.append(docker_args)
        assert docker_args[:6] == ["docker", "run", "--rm", "--network", "none", "--read-only"]
        container_script = docker_args[-1]
        assert container_script.startswith("/workspace/")
        rel_script = container_script[len("/workspace/") :]
        return backing_sbx.run_isolated_python(rel_script, timeout_seconds=timeout_s)

    ctr_env = ContainerSandboxEnv(
        run_ctr, runs_root=tmp_path, container_runner=_simulated_docker_daemon
    )
    cfg_ctr = {"configurable": {"thread_id": run_ctr}}
    saver_c, conn_c = create_sqlite_checkpointer(ctr_env)
    try:
        g_c = build_specaudit_graph(
            checkpointer=saver_c,
            env_factory=lambda _state: ctr_env,
        )
        g_c.invoke(
            {
                "run_id": run_ctr,
                "runs_root": str(tmp_path),
                "env_backend": "container",
                "host_probe_path": str(host_secret),
                "brief": {
                    "our_product": "本品 Nova-X",
                    "scenario": "feature_launch",
                    "core_decision": "容器后端全流程采集与解析验证",
                },
                "source_targets": default_p1_source_targets(),
            },
            config=cfg_ctr,
        )
        s2_c = g_c.invoke(Command(resume={"approved": True}), config=cfg_ctr)
        assert s2_c["isolation_meta"]["backend_kind"] == "container"
        assert s2_c["isolation_meta"]["parent_dir_blocked"] is True
        # Collector worker + Analyst price script + Auditor independent recomputation all ran via container!
        assert len(recorded_docker_cmds) >= 3
        assert len(s2_c["claim_ids"]) == 4
    finally:
        conn_c.close()

def test_isolated_missing_snapshot_never_calls_host_fetcher(tmp_path: Path) -> None:
    from core.collector import collect_and_parse_isolated

    env = ProcessSandboxEnv("isolated_fetch", runs_root=tmp_path)
    db = RunDatabase(env)
    target = dict(default_p1_source_targets()[0])
    del target["raw_html"]
    target["original_url"] = "internal://missing"
    calls = []
    records, meta = collect_and_parse_isolated(env, db, [target], fetcher=calls.append)
    assert calls == []
    assert records[0][0].capture_status == "failed"
    assert meta["worker_pid"] != os.getpid()
