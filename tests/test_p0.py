"""P0 unit and integration tests covering isolation, calculation guards, and Level 1 gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.calculator import (
    ComparableConditionError,
    compute_sku_price_diff,
    compute_voc_mention_rate,
    compute_within_sample_support,
    normalize_storage_gb,
)
from core.db import RunDatabase
from core.env import LocalIsolatedEnv, SandboxSecurityError
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    EvidenceRecord,
    EvidenceSpan,
)
from core.verifier import (
    evaluate_recommendation_gate,
    filter_records_for_export,
    verify_claim_level1,
)
from scripts.run_p0_pilot import run_p0_pilot


def _seed_single_evidence(
    env: LocalIsolatedEnv,
    db: RunDatabase,
    evidence_id: str = "src_001",
    text: str = "PhoneA 12+256G 官方首发价 3999 元。",
    sensitivity: str = "public",
) -> EvidenceRecord:
    paths = env.save_snapshot_pair(evidence_id, f"<p>{text}</p>", text)
    rec = EvidenceRecord(
        evidence_id=evidence_id,
        source_type="official_spec",
        sku_name="CN_PhoneA_12_256",
        captured_at="2026-11-25T12:00:00Z",
        original_url=f"https://example.invalid/{evidence_id}",
        sha256=paths["sha256"],
        snapshot_html_path=paths["snapshot_html_path"],
        plain_text_path=paths["plain_text_path"],
        sensitivity=sensitivity,  # type: ignore[arg-type]
    )
    db.save_evidence(rec)
    return rec


def test_environment_isolation_and_path_traversal(tmp_path: Path) -> None:
    env_a = LocalIsolatedEnv("run_a", runs_root=tmp_path)
    env_b = LocalIsolatedEnv("run_b", runs_root=tmp_path)

    env_a.write_text("snapshots/test.txt", "only_in_a")
    assert env_a.read_text("snapshots/test.txt") == "only_in_a"
    assert not env_b.resolve_path("snapshots/test.txt").exists()

    with pytest.raises(SandboxSecurityError):
        env_a.resolve_path("../../etc/passwd")

    with pytest.raises(SandboxSecurityError):
        LocalIsolatedEnv("../escape", runs_root=tmp_path)


def test_calculator_guards() -> None:
    assert normalize_storage_gb(1, "TB") == 1024.0
    assert normalize_storage_gb(256, "GB") == 256.0

    cond = {"region": "CN", "channel": "official", "price_type": "launch", "date": "2026-11-01"}
    ws = compute_sku_price_diff(
        "ws_001",
        {
            "sku_name": "PhoneA_12_256",
            "price_cny": 3999,
            "ram_gb": 12,
            "storage_gb": 256,
            "evidence_id": "src_001",
            "comparable_conditions": cond,
        },
        {
            "sku_name": "PhoneA_16_512",
            "price_cny": 4499,
            "ram_gb": 16,
            "storage_gb": 512,
            "evidence_id": "src_002",
            "comparable_conditions": cond,
        },
    )
    assert ws.result == 500
    assert ws.attribution_note is not None
    assert "多变量同时变化" in ws.attribution_note

    with pytest.raises(ComparableConditionError):
        compute_sku_price_diff(
            "ws_bad",
            {
                "sku_name": "PhoneA",
                "price_cny": 3999,
                "evidence_id": "src_001",
                "comparable_conditions": cond,
            },
            {
                "sku_name": "PhoneB",
                "price_cny": 3699,
                "evidence_id": "src_002",
                "comparable_conditions": {**cond, "price_type": "promo"},
            },
        )

    ws_cov = compute_within_sample_support(
        "ws_cov",
        "ltpo",
        [
            {"sku_name": "A", "value": True},
            {"sku_name": "B", "value": False},
            {"sku_name": "C", "value": None},
        ],
        cond,
    )
    assert ws_cov.result == "1/2"
    assert "N/A" in (ws_cov.attribution_note or "")

    with pytest.raises(ValueError):
        compute_voc_mention_rate("ws_voc", "heat", 3, 0, "JD", "30d", "user_id", ["src_003"])


def test_level1_verifier_true_and_false_cases(tmp_path: Path) -> None:
    env = LocalIsolatedEnv("run_v", runs_root=tmp_path)
    db = RunDatabase(env)
    _seed_single_evidence(env, db, "src_001", "PhoneA 12+256G 官方首发价 3999 元。")

    # Valid fact claim
    valid_fact = AuditableClaim(
        claim_id="c1",
        sub_question_id="sq1",
        claim_type="fact",
        claim_text="PhoneA 12+256G 官方首发价为 3999 元。",
        business_impact="价格基准",
        evidence_spans=[
            EvidenceSpan(
                evidence_id="src_001",
                exact_quote="PhoneA 12+256G 官方首发价 3999 元。",
                dom_locator="p[0]",
            )
        ],
    )
    res = verify_claim_level1(valid_fact, db, env)
    assert res.verification.source_exists is True
    assert res.verification.quote_exact_match is True
    assert res.verification.numeric_consistent == "pass"

    # Missing source ID
    bad_id = valid_fact.model_copy(
        update={
            "claim_id": "c2",
            "evidence_spans": [
                EvidenceSpan(evidence_id="src_999", exact_quote="3999 元", dom_locator="p[0]")
            ],
        }
    )
    res_bad_id = verify_claim_level1(bad_id, db, env)
    assert res_bad_id.verification.source_exists is False
    assert res_bad_id.verification.quote_exact_match is False

    # Tampered number in fact claim
    bad_num = valid_fact.model_copy(
        update={"claim_id": "c3", "claim_text": "PhoneA 12+256G 官方首发价为 2999 元。"}
    )
    res_bad_num = verify_claim_level1(bad_num, db, env)
    assert res_bad_num.verification.source_exists is True
    assert res_bad_num.verification.quote_exact_match is True
    assert res_bad_num.verification.numeric_consistent == "fail"

    # Truncated / non-matching quote
    bad_quote = valid_fact.model_copy(
        update={
            "claim_id": "c4",
            "evidence_spans": [
                EvidenceSpan(
                    evidence_id="src_001",
                    exact_quote="不存在于原文的伪造片段",
                    dom_locator="p[0]",
                )
            ],
        }
    )
    res_bad_quote = verify_claim_level1(bad_quote, db, env)
    assert res_bad_quote.verification.source_exists is True
    assert res_bad_quote.verification.quote_exact_match is False

    # Tampered plain-text file on disk fails SHA-256 check
    env.write_text("plaintext/src_001.txt", "被篡改的文件内容 3999 元")
    res_tampered = verify_claim_level1(valid_fact, db, env)
    assert res_tampered.verification.source_exists is False


def test_cascading_gate_and_internal_leakage_filter(tmp_path: Path) -> None:
    env = LocalIsolatedEnv("run_gate", runs_root=tmp_path)
    db = RunDatabase(env)
    r_pub = _seed_single_evidence(env, db, "src_pub", "公开参数 120Hz", sensitivity="public")
    r_int = _seed_single_evidence(env, db, "src_int", "内部机密数据", sensitivity="internal_only")

    filtered = filter_records_for_export([r_pub, r_int], "external_demo")
    assert [r.evidence_id for r in filtered] == ["src_pub"]

    reg_path = db.export_evidence_registry("exports/public_reg.json", external_demo=True)
    exported = json.loads(reg_path.read_text(encoding="utf-8"))
    assert [r["evidence_id"] for r in exported] == ["src_pub"]

    c_ok = verify_claim_level1(
        AuditableClaim(
            claim_id="c_ok",
            sub_question_id="sq1",
            claim_type="fact",
            claim_text="公开参数 120Hz",
            business_impact="b",
            evidence_spans=[
                EvidenceSpan(evidence_id="src_pub", exact_quote="公开参数 120Hz", dom_locator="p")
            ],
        ),
        db,
        env,
    )
    c_ok.verification.human_review = "approved"

    c_rejected = c_ok.model_copy(deep=True)
    c_rejected.claim_id = "c_rej"
    c_rejected.verification.human_review = "rejected"

    rec = ActionRecommendation(
        rec_id="r1",
        action_tag="Keep",
        recommendation_text="保留特性",
        supporting_claim_ids=["c_ok", "c_rej"],
        expected_benefit="b",
        tradeoffs="t",
        validation_conditions="v",
    )
    evaluated = evaluate_recommendation_gate(rec, {"c_ok": c_ok, "c_rej": c_rejected})
    assert evaluated.publishable is False

    rec.supporting_claim_ids = ["c_ok"]
    evaluated_ok = evaluate_recommendation_gate(rec, {"c_ok": c_ok, "c_rej": c_rejected})
    assert evaluated_ok.publishable is True


def test_p0_pilot_end_to_end(tmp_path: Path) -> None:
    pack_path = run_p0_pilot(runs_root=tmp_path, run_id="p0_test")
    assert pack_path.exists()
    pack_text = pack_path.read_text(encoding="utf-8")
    pack = json.loads(pack_text)

    # Researcher-visible pack must not leak answer-key hints
    for forbidden in ("decoy", "干扰项", "待人工研究员识别"):
        assert forbidden not in pack_text

    claims = {c["claim_id"]: c for c in pack["claims"]}
    assert claims["claim_001"]["verification"]["numeric_consistent"] == "pass"
    assert claims["claim_002"]["verification"]["numeric_consistent"] == "pass"
    assert claims["claim_003"]["verification"]["quote_exact_match"] is True
    assert "claim_004" in claims
    assert claims["claim_004"]["verification"]["quote_exact_match"] is True
    # Recommendations remain unpublishable until human review approves supporting claims
    assert pack["recommendations"][0]["publishable"] is False

    # Verify ws_002 LTPO inputs are grounded in matching-SKU spec snapshots
    ws_map = {w["worksheet_id"]: w for w in pack["worksheets"]}
    ws_ltpo = ws_map["ws_002"]
    assert ws_ltpo["denominator"] == 3
    assert ws_ltpo["result"] == "2/3"

    reg = {
        r["evidence_id"]: r
        for r in json.loads(
            (tmp_path / "p0_test" / "exports" / "evidence_registry.json").read_text(
                encoding="utf-8"
            )
        )
    }
    for inp in ws_ltpo["input_records"]:
        rec = reg[inp["evidence_id"]]
        assert rec["sku_name"] == inp["sku_name"]
        assert rec["source_type"] == "official_spec"
        plain = (tmp_path / "p0_test" / rec["plain_text_path"]).read_text(encoding="utf-8")
        assert "LTPO" in plain

    public_reg = json.loads(
        (tmp_path / "p0_test" / "exports" / "evidence_registry_public.json").read_text(
            encoding="utf-8"
        )
    )
    assert all(r["sensitivity"] in ("public", "licensed") for r in public_reg)

    answer_key = json.loads(
        (tmp_path / "p0_test" / "exports" / "p0_eval_answer_key.json").read_text(
            encoding="utf-8"
        )
    )
    assert answer_key["expected_rejected_claims"][0]["claim_id"] == "claim_004"


def test_metric_exact_value_sign_and_unit_check(tmp_path: Path) -> None:
    env = LocalIsolatedEnv("run_metric", runs_root=tmp_path)
    db = RunDatabase(env)
    _seed_single_evidence(env, db, "src_001", "PhoneA 12+256G 官方首发价 3999 元。")

    cond = {"region": "CN", "channel": "official", "price_type": "launch", "date": "2026-11-01"}
    ws = compute_sku_price_diff(
        "ws_500",
        {"sku_name": "A_12_256", "price_cny": 3999, "ram_gb": 12, "storage_gb": 256,
         "evidence_id": "src_001", "comparable_conditions": cond},
        {"sku_name": "A_16_512", "price_cny": 4499, "ram_gb": 16, "storage_gb": 512,
         "evidence_id": "src_001", "comparable_conditions": cond},
    )
    assert ws.canonical_statement == "版本总价差为 500 元"
    db.save_worksheet(ws)

    base = AuditableClaim(
        claim_id="m_base",
        sub_question_id="sq1",
        claim_type="metric",
        claim_text="两版本的版本总价差为 500 元。",
        business_impact="定价",
        worksheet_id="ws_500",
        evidence_spans=[
            EvidenceSpan(evidence_id="src_001", exact_quote="PhoneA 12+256G 官方首发价 3999 元。", dom_locator="p")
        ],
    )

    def _check(text: str) -> str:
        c = base.model_copy(deep=True)
        c.claim_text = text
        return verify_claim_level1(c, db, env).verification.numeric_consistent

    # Positives: canonical statement, optionally alongside the worksheet's own input prices.
    assert _check("两版本的版本总价差为 500 元。") == "pass"
    assert _check("从 3999 元到 4,499 元，版本总价差为 500 元。") == "pass"

    # Negatives: wrong magnitude, sign flips, unit swaps, separators, stray amounts.
    for bad_text in (
        "两版本总价差为 1500 元。",
        "两版本总价差为 -500 元。",
        "两版本总价差为 500%。",
        "两版本价差 1,500 元",
        "两版本价差 \u2212500 元",
        "两版本价差 1500 元，另赠 500 元券",
        "版本总价差为 500 元，另赠 500 元券",
        "版本总价差为 500 元，实际为 1,500 元",
        "版本总价差为 \u2212500 元",
    ):
        assert _check(bad_text) == "fail", bad_text


def test_parse_amounts_handles_separators_and_unicode_minus() -> None:
    from decimal import Decimal

    from core.verifier import parse_amounts

    assert parse_amounts("价差 1,500 元") == [(Decimal("1500"), "元")]
    assert parse_amounts("价差 1，500 元") == [(Decimal("1500"), "元")]
    assert parse_amounts("价差 \u2212500 元") == [(Decimal("-500"), "元")]
    assert parse_amounts("价差 －500 元") == [(Decimal("-500"), "元")]
    assert parse_amounts("16+512G 售价 4499 元") == [(Decimal("4499"), "元")]


def test_pilot_worksheet_rejects_reviewer_counterexamples(tmp_path: Path) -> None:
    """Reproduce the reviewer's three bypasses against the real pilot ws_001 (500 元)."""
    run_p0_pilot(runs_root=tmp_path, run_id="p0_cx")
    env = LocalIsolatedEnv("p0_cx", runs_root=tmp_path)
    db = RunDatabase(env)
    original = db.get_claim("claim_002")
    assert original is not None
    assert original.verification.numeric_consistent == "pass"

    for bad_text in (
        "两版本价差 1,500 元",
        "两版本价差 \u2212500 元",
        "两版本价差 1500 元，另赠 500 元券",
    ):
        c = original.model_copy(deep=True)
        c.claim_text = bad_text
        assert verify_claim_level1(c, db, env).verification.numeric_consistent == "fail", bad_text


def test_empty_and_multiline_quotes(tmp_path: Path) -> None:
    env = LocalIsolatedEnv("run_quote", runs_root=tmp_path)
    db = RunDatabase(env)
    _seed_single_evidence(env, db, "src_q", "第一行内容\n第二行内容")

    for bad_quote in ("", "   \n\t  "):
        c = AuditableClaim(
            claim_id="q_bad",
            sub_question_id="sq1",
            claim_type="inference",
            claim_text="无数值推断结论",
            business_impact="b",
            evidence_spans=[EvidenceSpan(evidence_id="src_q", exact_quote=bad_quote, dom_locator="p")],
        )
        res = verify_claim_level1(c, db, env)
        assert res.verification.quote_exact_match is False

    c_multiline = AuditableClaim(
        claim_id="q_ok",
        sub_question_id="sq1",
        claim_type="inference",
        claim_text="无数值推断结论",
        business_impact="b",
        evidence_spans=[
            EvidenceSpan(evidence_id="src_q", exact_quote="第一行内容  \n  第二行内容", dom_locator="p")
        ],
    )
    res_ok = verify_claim_level1(c_multiline, db, env)
    assert res_ok.verification.quote_exact_match is True


def test_missing_sensitivity_blocked_on_ingest_and_export(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        EvidenceRecord(
            evidence_id="src_missing",
            source_type="internal_doc",
            sku_name="CN_Internal",
            captured_at="2026-11-25T12:00:00Z",
            original_url="internal://secret",
            sha256="abc",
            snapshot_html_path="snapshots/src_missing.html",
            plain_text_path="plaintext/src_missing.txt",
        )  # type: ignore[call-arg]

    # Also verify legacy/raw SQLite row with unknown sensitivity is excluded from external_demo
    env = LocalIsolatedEnv("run_legacy", runs_root=tmp_path)
    db = RunDatabase(env)
    _seed_single_evidence(env, db, "src_pub", "公开内容", sensitivity="public")
    with db._connect() as conn:
        conn.execute(
            """
            INSERT INTO evidence_records (evidence_id, sku_name, sensitivity, sha256, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "src_unknown",
                "CN_Internal",
                "unknown",
                "deadbeef",
                json.dumps(
                    {
                        "evidence_id": "src_unknown",
                        "source_type": "internal_doc",
                        "sku_name": "CN_Internal",
                        "captured_at": "2026-11-25T12:00:00Z",
                        "original_url": "internal://secret",
                        "sha256": "deadbeef",
                        "snapshot_html_path": "snapshots/src_unknown.html",
                        "plain_text_path": "plaintext/src_unknown.txt",
                        "sensitivity": "internal_only",
                        "capture_status": "complete",
                    }
                ),
            ),
        )
    reg_path = db.export_evidence_registry("exports/ext.json", external_demo=True)
    exported_ids = [r["evidence_id"] for r in json.loads(reg_path.read_text(encoding="utf-8"))]
    assert exported_ids == ["src_pub"]
