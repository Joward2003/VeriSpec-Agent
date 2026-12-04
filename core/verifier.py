"""Level 1 deterministic verification and release/export gates."""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Literal, Optional, Tuple

from core.db import RunDatabase
from core.env import EnvironmentBackend
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    CalculationWorksheet,
    EvidenceRecord,
    VerificationStatus,
)

_NUMBER_RE = re.compile(r"(?<![A-Za-z_])([+-]?\d+(?:\.\d+)?)")

# Sign characters: ASCII +/-, Unicode minus (U+2212), en dash, small/fullwidth hyphen-minus, fullwidth plus.
_SIGN_CHARS = "+\\-\u2212\u2013\ufe63\uff0d\uff0b"
_NEGATIVE_SIGNS = {"-", "\u2212", "\u2013", "\ufe63", "\uff0d"}
_UNIT_SURFACES = r"元|CNY|%|％|GB|TB|mAh|W|Hz|g"
# Full amount token: optional sign, digits with optional thousands separators (, or ，), optional decimals, unit.
_AMOUNT_RE = re.compile(
    rf"(?<![\d.,，])([{_SIGN_CHARS}]?)\s*((?:\d{{1,3}}(?:[,，]\d{{3}})+|\d+)(?:\.\d+)?)\s*({_UNIT_SURFACES})"
)
_UNIT_SURFACE_MAP = {
    "CNY": {"元", "CNY"},
    "%": {"%", "％"},
    "GB": {"GB"},
    "TB": {"TB"},
    "mAh": {"mAh"},
    "W": {"W"},
    "Hz": {"Hz"},
    "g": {"g"},
}


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _extract_numbers(text: str) -> List[str]:
    return _NUMBER_RE.findall(text)


def parse_amounts(text: str) -> List[Tuple[Decimal, str]]:
    """Parse every complete signed amount+unit token (handles 1,500 / −500 / ＋500)."""
    amounts: List[Tuple[Decimal, str]] = []
    for sign, digits, unit in _AMOUNT_RE.findall(text):
        value = Decimal(digits.replace(",", "").replace("，", ""))
        if sign in _NEGATIVE_SIGNS:
            value = -value
        amounts.append((value, unit))
    return amounts


def _to_decimal(value: object) -> Optional[Decimal]:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _metric_matches_text(ws: CalculationWorksheet, claim_text: str) -> Tuple[bool, str]:
    """Bind the worksheet's metric to a specific statement inside claim_text.

    Rules:
    1. The program-generated ``canonical_statement`` must appear exactly once (whitespace-normalized).
    2. Every other amount in claim_text sharing the metric's unit family must be one of the
       worksheet's own input values (e.g. the two SKU prices). Any stray amount such as an
       unrelated coupon value, a different total, or a sign-flipped figure fails the check.
    """
    if not ws.canonical_statement:
        return False, f"Worksheet {ws.worksheet_id} has no program-generated canonical_statement."

    norm_text = _normalize_ws(claim_text)
    norm_stmt = _normalize_ws(ws.canonical_statement)
    occurrences = norm_text.count(norm_stmt)
    if occurrences != 1:
        return False, (
            f"Canonical statement {ws.canonical_statement!r} must appear exactly once "
            f"(found {occurrences})."
        )

    allowed_surfaces = _UNIT_SURFACE_MAP.get(ws.unit)
    if allowed_surfaces is None:
        # Non-unit metrics (e.g. count_ratio) are bound solely by the canonical statement.
        return True, ""

    expected = _to_decimal(ws.result)
    allowed_inputs = {
        d for d in (_to_decimal(r.get("value")) for r in ws.input_records) if d is not None
    }

    remaining = [v for v, u in parse_amounts(norm_text) if u in allowed_surfaces]
    # Consume the single amount that belongs to the canonical statement.
    stmt_amounts = [v for v, u in parse_amounts(norm_stmt) if u in allowed_surfaces]
    for v in stmt_amounts:
        if v in remaining:
            remaining.remove(v)
    if expected is not None and expected not in stmt_amounts:
        return False, "Canonical statement does not carry the worksheet result."

    stray = [str(v) for v in remaining if v not in allowed_inputs]
    if stray:
        return False, f"Unbound {ws.unit} amounts in claim_text: {stray}"
    return True, ""


def verify_claim_level1(
    claim: AuditableClaim,
    db: RunDatabase,
    env: EnvironmentBackend,
) -> AuditableClaim:
    """Run deterministic Level 1 checks and populate VerificationStatus.

    Checks:
    1. Every EvidenceSpan's evidence_id exists in RunDatabase and its plain-text SHA-256 matches.
    2. Every EvidenceSpan's exact_quote appears in the corresponding plain-text stream.
    3. For metric claims: worksheet_id exists and its result appears in claim_text.
       For fact claims: any numeric values in claim_text appear in the bound quotes.
       For inference claims without worksheet_id: numeric_consistent is 'not_applicable'.
    """
    errors: List[str] = []
    if not claim.evidence_spans:
        errors.append("Claim has no evidence_spans.")
        claim.verification = VerificationStatus(
            source_exists=False,
            quote_exact_match=False,
            numeric_consistent="fail" if claim.claim_type == "metric" else "not_applicable",
            level1_errors=errors,
            semantic_support=claim.verification.semantic_support,
            comparison_consistent=claim.verification.comparison_consistent,
            counterexample_checked=claim.verification.counterexample_checked,
            verifier_notes=claim.verification.verifier_notes,
            human_review=claim.verification.human_review,
            reviewer_comment=claim.verification.reviewer_comment,
            reviewed_at=claim.verification.reviewed_at,
        )
        return claim

    all_sources_exist = True
    all_quotes_match = True
    combined_quote_text_parts: List[str] = []

    for span in claim.evidence_spans:
        record = db.get_evidence(span.evidence_id)
        if record is None:
            all_sources_exist = False
            all_quotes_match = False
            span.quote_verified = False
            errors.append(f"Missing evidence_id in ledger: {span.evidence_id}")
            continue

        try:
            plain_text = env.read_text(record.plain_text_path)
        except FileNotFoundError:
            all_sources_exist = False
            all_quotes_match = False
            span.quote_verified = False
            errors.append(f"Plain text file missing for {span.evidence_id}: {record.plain_text_path}")
            continue

        actual_sha = hashlib.sha256(plain_text.encode("utf-8")).hexdigest()
        if actual_sha != record.sha256:
            all_sources_exist = False
            all_quotes_match = False
            span.quote_verified = False
            errors.append(
                f"SHA-256 mismatch for {span.evidence_id}: expected {record.sha256}, got {actual_sha}"
            )
            continue

        norm_quote = _normalize_ws(span.exact_quote)
        if not norm_quote:
            all_quotes_match = False
            span.quote_verified = False
            errors.append(f"Empty or whitespace-only quote for {span.evidence_id}")
        elif norm_quote in _normalize_ws(plain_text):
            span.quote_verified = True
            combined_quote_text_parts.append(span.exact_quote)
        else:
            all_quotes_match = False
            span.quote_verified = False
            errors.append(f"Quote did not match plain text for {span.evidence_id}")

    numeric_status: Literal["pass", "fail", "not_applicable"] = "not_applicable"
    if claim.claim_type == "metric":
        if not claim.worksheet_id:
            numeric_status = "fail"
            errors.append("Metric claim missing worksheet_id.")
        else:
            ws = db.get_worksheet(claim.worksheet_id)
            if ws is None:
                numeric_status = "fail"
                errors.append(f"Missing calculation worksheet: {claim.worksheet_id}")
            else:
                ok, reason = _metric_matches_text(ws, claim.claim_text)
                if ok:
                    numeric_status = "pass"
                else:
                    numeric_status = "fail"
                    errors.append(f"[{claim.worksheet_id}] {reason}")
    elif claim.claim_type == "fact":
        claim_nums = _extract_numbers(claim.claim_text)
        if claim_nums:
            quote_nums = set(_extract_numbers(" ".join(combined_quote_text_parts)))
            missing_nums = [n for n in claim_nums if n not in quote_nums]
            if missing_nums:
                numeric_status = "fail"
                errors.append(f"Fact claim numbers not grounded in quotes: {missing_nums}")
            else:
                numeric_status = "pass"

    claim.verification = VerificationStatus(
        source_exists=all_sources_exist,
        quote_exact_match=all_quotes_match,
        numeric_consistent=numeric_status,
        level1_errors=errors,
        semantic_support=claim.verification.semantic_support,
        comparison_consistent=claim.verification.comparison_consistent,
        counterexample_checked=claim.verification.counterexample_checked,
        verifier_notes=claim.verification.verifier_notes,
        human_review=claim.verification.human_review,
        reviewer_comment=claim.verification.reviewer_comment,
        reviewed_at=claim.verification.reviewed_at,
    )
    return claim


def is_claim_publishable(claim: AuditableClaim) -> bool:
    """Return True only when applicable Level 1 checks pass and Level 3 is approved."""
    v = claim.verification
    l1_ok = v.source_exists and v.quote_exact_match and v.numeric_consistent != "fail"
    l3_ok = v.human_review == "approved"
    return l1_ok and l3_ok


def is_claim_exportable(
    claim: AuditableClaim,
    db: RunDatabase,
    export_mode: str,
) -> bool:
    """Block claims backed by internal_only (or non-allowlisted) evidence in external_demo mode.

    Inspects both direct ``evidence_spans`` and any ``CalculationWorksheet.input_records``
    referenced by ``worksheet_id``.
    """
    if export_mode != "external_demo":
        return True

    referenced_ids: set[str] = {span.evidence_id for span in claim.evidence_spans}
    if claim.worksheet_id:
        ws = db.get_worksheet(claim.worksheet_id)
        if ws is None:
            return False
        for inp in ws.input_records:
            ev_id = inp.get("evidence_id")
            if ev_id:
                referenced_ids.add(str(ev_id))
            for eid in inp.get("evidence_ids") or []:
                referenced_ids.add(str(eid))

    if not referenced_ids:
        return False

    for ev_id in referenced_ids:
        rec = db.get_evidence(ev_id)
        if rec is None or rec.sensitivity not in ("public", "licensed"):
            return False
    return True


def evaluate_recommendation_gate(
    rec: ActionRecommendation,
    claims_by_id: Dict[str, AuditableClaim],
    *,
    db: Optional[RunDatabase] = None,
    export_mode: str = "internal_review",
) -> ActionRecommendation:
    """Cascading publish gate: a recommendation is publishable iff all supporting claims
    pass publishability and (when exporting externally) sensitivity exportability."""
    if not rec.supporting_claim_ids:
        rec.publishable = False
        return rec

    def _ok(cid: str) -> bool:
        claim = claims_by_id.get(cid)
        if claim is None or not is_claim_publishable(claim):
            return False
        if db is not None and not is_claim_exportable(claim, db, export_mode):
            return False
        return True

    rec.publishable = all(_ok(cid) for cid in rec.supporting_claim_ids)
    return rec


def filter_records_for_export(
    records: List[EvidenceRecord], export_mode: str
) -> List[EvidenceRecord]:
    """Allow only public/licensed records when exporting external_demo bundles."""
    if export_mode == "external_demo":
        return [r for r in records if r.sensitivity in ("public", "licensed")]
    return list(records)
