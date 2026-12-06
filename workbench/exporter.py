"""Offline single-file HTML workbench exporter with external_demo sanitization."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from core.db import RunDatabase
from core.env import LocalIsolatedEnv
from core.schemas import AuditTrailExport, ResearchBrief, ResearchPlan, WrittenReport
from core.synthesizer import build_report_sections, first_nonempty_line
from core.verifier import (
    evaluate_recommendation_gate,
    is_claim_exportable,
    is_claim_publishable,
)
from core.voc_analysis import analyze_voc
from core.writer_agent import ReportWriterAgent, sanitize_written_report_for_external
from workbench.office_exporter import export_report_docx, export_worksheets_xlsx

DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parent / "template.html"
_SAFE_PLACEHOLDER = "__SPECAUDIT_PAYLOAD_JSON__"


def _safe_json_for_script_tag(payload: Dict[str, Any]) -> str:
    """Serialize JSON safely so embedded ``</script>`` sequences cannot break HTML script boundaries."""
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    return raw.replace("</", "<\\/")


def export_workbench_html(
    env: LocalIsolatedEnv,
    db: RunDatabase,
    *,
    output_rel_path: str,
    run_id: str,
    brief_dict: Dict[str, Any],
    plan_version: int,
    report_version: int,
    report_content_sha256: str,
    export_mode: str = "internal_review",
    report_status: str = "complete",
    analysis_gaps: Optional[List[str]] = None,
    isolation_meta: Optional[Dict[str, Any]] = None,
    rewritten_prompt: str = "",
    audit_trail: Optional[Dict[str, Any]] = None,
    report_sections: Optional[Dict[str, Any]] = None,
    plan_dict: Optional[Dict[str, Any]] = None,
    xlsx_path: Optional[Path] = None,
    docx_path: Optional[Path] = None,
    only_publishable: bool = False,
    template_path: Optional[Path] = None,
) -> Path:
    """Render an offline self-contained ``srcdoc`` + ``CSS.highlights`` workbench HTML file."""
    tpl_file = Path(template_path) if template_path else DEFAULT_TEMPLATE_PATH
    html_tpl = tpl_file.read_text(encoding="utf-8")

    # Enforce strict external_demo redaction before anything enters the HTML payload.
    is_external = export_mode == "external_demo"
    if is_external:
        safe_brief = {
            "brief_id": str(brief_dict.get("brief_id", "")),
            "our_product": str(brief_dict.get("our_product", "")),
            "scenario": str(brief_dict.get("scenario", "")),
            "target_market": str(brief_dict.get("target_market", "")),
            "target_users": str(brief_dict.get("target_users", "")),
            "core_decision": str(brief_dict.get("core_decision", "")),
        }
        safe_rewritten = "" if any(c in (rewritten_prompt or "") for c in (brief_dict.get("constraints") or [])) else rewritten_prompt
    else:
        ResearchBrief.model_validate(brief_dict)
        safe_brief = dict(brief_dict)
        safe_rewritten = rewritten_prompt

    all_claims = db.list_claims()
    filtered_claims = []
    for c in all_claims:
        if not is_claim_exportable(c, db, export_mode):
            continue
        if only_publishable and not is_claim_publishable(c):
            continue
        filtered_claims.append(c)

    exported_claim_ids = {c.claim_id for c in filtered_claims}
    all_recs = db.list_recommendations()
    filtered_recs = [
        r.model_dump()
        for r in all_recs
        if (not only_publishable or r.publishable)
        and all(cid in exported_claim_ids for cid in r.supporting_claim_ids)
    ]

    # Only embed worksheets referenced by surviving claims and containing non-internal evidence.
    referenced_ws_ids = {c.worksheet_id for c in filtered_claims if c.worksheet_id}
    filtered_worksheets: List[Dict[str, Any]] = []
    for wid in sorted(referenced_ws_ids):
        ws = db.get_worksheet(wid)
        if ws is None:
            continue
        filtered_worksheets.append(ws.model_dump())

    # Only embed HTML snapshots that belong to surviving claims' spans and pass export_mode sensitivity.
    evidences = db.list_evidence(exclude_internal=is_external)
    allowed_ev_ids = {e.evidence_id for e in evidences}
    snapshots: Dict[str, str] = {}
    evidence_meta: Dict[str, Dict[str, str]] = {}
    for e in evidences:
        if e.evidence_id not in allowed_ev_ids:
            continue
        parsed_u = urlparse(e.original_url or "")
        evidence_meta[e.evidence_id] = {
            "sku_name": e.sku_name,
            "source_type": e.source_type,
            "domain": parsed_u.netloc or e.channel,
            "original_url": e.original_url,
            "captured_at": e.captured_at,
            "published_at": e.published_at or "",
        }
        try:
            snapshots[e.evidence_id] = env.read_text(e.snapshot_html_path)
        except FileNotFoundError:
            continue

    candidate_list = (
        list(plan_dict.get("candidate_skus") or [])
        if isinstance(plan_dict, dict) and plan_dict.get("candidate_skus")
        else list((report_sections or {}).get("comparison_set") or [])
    )
    spec_matrix: List[Dict[str, Any]] = []
    for item in candidate_list:
        sku_name = str(item.get("sku_name") or "")
        if not sku_name or (is_external and sku_name.startswith("Internal_")):
            continue
        specs = db.get_specs(sku_name)
        ev_id = ""
        for field in ("price_cny", "supports_ltpo", "battery_mah", "charging_w", "ram_gb"):
            if field in specs and specs[field].get("evidence_id"):
                ev_id = str(specs[field]["evidence_id"])
                break
        if is_external and ev_id and ev_id not in allowed_ev_ids:
            continue
        spec_matrix.append(
            {
                "sku_name": sku_name,
                "role": str(item.get("role") or "对照机型"),
                "price_cny": specs.get("price_cny", {}).get("value"),
                "ram_gb": specs.get("ram_gb", {}).get("value"),
                "storage_gb": specs.get("storage_gb", {}).get("value"),
                "display_refresh_hz": specs.get("display_refresh_hz", {}).get("value"),
                "supports_ltpo": specs.get("supports_ltpo", {}).get("value"),
                "battery_mah": specs.get("battery_mah", {}).get("value"),
                "charging_w": specs.get("charging_w", {}).get("value"),
                "evidence_id": ev_id,
            }
        )

    office_downloads: Dict[str, str] = {}
    if xlsx_path is not None and Path(xlsx_path).is_file():
        office_downloads["xlsx_filename"] = Path(xlsx_path).name
        office_downloads["xlsx_b64"] = base64.b64encode(Path(xlsx_path).read_bytes()).decode("ascii")
    if docx_path is not None and Path(docx_path).is_file():
        office_downloads["docx_filename"] = Path(docx_path).name
        office_downloads["docx_b64"] = base64.b64encode(Path(docx_path).read_bytes()).decode("ascii")

    safe_sections: Dict[str, Any] = {}
    if report_sections:
        safe_sections = dict(report_sections)
        if is_external:
            bc = dict(safe_sections.get("business_context") or {})
            bc.pop("constraints", None)
            bc.pop("audience", None)
            safe_sections["business_context"] = bc
            safe_sections.pop("agent_trace", None)
            safe_sections["analysis_gaps"] = list(analysis_gaps or [])
            safe_sections["comparison_set"] = [
                item
                for item in (safe_sections.get("comparison_set") or [])
                if not str(item.get("sku_name", "")).startswith("Internal_")
            ]
            raw_wr = safe_sections.get("written_report")
            if isinstance(raw_wr, dict) and raw_wr.get("sections"):
                try:
                    brief_full = ResearchBrief.model_validate(brief_dict)
                    wr_obj = WrittenReport.model_validate(raw_wr)
                    safe_sections["written_report"] = sanitize_written_report_for_external(wr_obj, brief_full).model_dump()
                except Exception:
                    safe_sections.pop("written_report", None)

    payload = {
        "run_id": run_id,
        "export_mode": export_mode,
        "report_status": report_status,
        "plan_version": plan_version,
        "report_version": report_version,
        "report_content_sha256": report_content_sha256,
        "isolation_meta": isolation_meta or {"backend_kind": env.backend_kind},
        "analysis_gaps": list(analysis_gaps or []),
        "brief": safe_brief,
        "rewritten_prompt": safe_rewritten,
        "report_sections": safe_sections,
        "spec_matrix": spec_matrix,
        "evidence_meta": evidence_meta,
        "voc_analysis": analyze_voc(env, evidences),
        "office_downloads": office_downloads,
        "claims": [c.model_dump() for c in filtered_claims],
        "recommendations": filtered_recs,
        "worksheets": filtered_worksheets,
        "snapshots": snapshots,
        "audit_trail": audit_trail or {},
    }

    rendered = html_tpl.replace(_SAFE_PLACEHOLDER, _safe_json_for_script_tag(payload))
    return env.write_text(output_rel_path, rendered)


def _export_brief_for_mode(brief: ResearchBrief, export_mode: str) -> Dict[str, Any]:
    if export_mode == "external_demo":
        return {
            "brief_id": brief.brief_id,
            "our_product": brief.our_product,
            "scenario": brief.scenario,
            "target_market": brief.target_market,
            "target_users": brief.target_users,
            "core_decision": brief.core_decision,
        }
    return brief.model_dump()


def import_audit_trail_and_publish(
    env: LocalIsolatedEnv,
    db: RunDatabase,
    *,
    audit_trail_payload: Dict[str, Any],
    draft_payload: Dict[str, Any],
    expected_report_sha256: str,
    rewritten_prompt: str = "",
) -> Dict[str, Any]:
    """Import an offline-exported ``audit_trail.json``, enforce version SHA-256 binding and release gates."""
    audit_trail = AuditTrailExport.model_validate(audit_trail_payload)
    if audit_trail.report_content_sha256 != expected_report_sha256:
        return {
            "published": False,
            "publish_rejected_reason": (
                "Audit trail rejected: report_content_sha256 mismatch (stale review version)."
            ),
            "audit_trail_path": None,
            "published_report_path": None,
            "published_workbench_path": None,
            "published_claim_ids": [],
            "published_recommendation_ids": [],
            "excluded_claim_ids": [],
        }

    decision_map = {
        str(item.get("claim_id") or ""): item
        for item in audit_trail.claim_decisions
        if isinstance(item, dict) and item.get("claim_id")
    }
    updated_claims = []
    for claim in db.list_claims():
        d = decision_map.get(claim.claim_id)
        if d is not None:
            status_val = str(d.get("human_review") or "pending")
            if status_val in {"pending", "approved", "rejected", "revision_requested"}:
                claim.verification.human_review = status_val  # type: ignore[assignment]
            comment = d.get("reviewer_comment")
            claim.verification.reviewer_comment = str(comment) if comment is not None else None
            claim.verification.reviewed_at = audit_trail.reviewed_at
        db.save_claim(claim)
        updated_claims.append(claim)

    export_mode = audit_trail.export_mode
    claims_by_id = {c.claim_id: c for c in updated_claims}
    updated_recs = [
        evaluate_recommendation_gate(r, claims_by_id, db=db, export_mode=export_mode)
        for r in db.list_recommendations()
    ]
    for rec in updated_recs:
        db.save_recommendation(rec)

    pub_claim_objs = [
        c
        for c in updated_claims
        if is_claim_publishable(c) and is_claim_exportable(c, db, export_mode)
    ]
    pub_rec_objs = [r for r in updated_recs if r.publishable]
    excluded_claim_ids = [
        c.claim_id
        for c in updated_claims
        if not (is_claim_publishable(c) and is_claim_exportable(c, db, export_mode))
    ]

    report_version = int(draft_payload.get("report_version") or audit_trail.report_version)
    plan_version = int(draft_payload.get("plan_version") or audit_trail.plan_version)
    brief_obj = ResearchBrief.model_validate(draft_payload["brief"])
    plan_obj = ResearchPlan.model_validate(draft_payload["plan"])

    if export_mode == "external_demo":
        pub_ev = db.list_evidence(exclude_internal=True)
        usable_pub = [e for e in pub_ev if first_nonempty_line(env, e) is not None]
        if not usable_pub:
            export_status = "no_usable_evidence"
        elif len(usable_pub) < len(pub_ev):
            export_status = "partial_evidence"
        else:
            export_status = "complete"
        export_gaps: List[str] = []
    else:
        export_status = str(draft_payload.get("report_status") or "complete")
        export_gaps = [str(g) for g in (draft_payload.get("analysis_gaps") or [])]

    pub_sections = build_report_sections(
        brief_obj,
        plan_obj,
        pub_claim_objs,
        pub_rec_objs,
        export_gaps,
        export_mode=export_mode,
        executive_summary=None,
    )
    has_internal_ev = any(
        e.sensitivity == "internal_only" for e in db.list_evidence(exclude_internal=False)
    )
    raw_draft_wr = draft_payload.get("written_report")
    if export_mode == "external_demo" and (has_internal_ev or excluded_claim_ids or not raw_draft_wr):
        pub_written_dict = ReportWriterAgent(llm_client=None).write_report(
            brief=brief_obj,
            plan=plan_obj,
            env=env,
            db=db,
            claims=pub_claim_objs,
            recommendations=pub_rec_objs,
            analysis_gaps=export_gaps,
            export_mode="external_demo",
            report_status=export_status,
        ).model_dump()
    elif isinstance(raw_draft_wr, dict) and raw_draft_wr.get("sections"):
        parsed_wr = WrittenReport.model_validate(raw_draft_wr)
        if export_mode == "external_demo":
            parsed_wr = sanitize_written_report_for_external(parsed_wr, brief_obj)
        pub_written_dict = parsed_wr.model_dump()
    else:
        pub_written_dict = ReportWriterAgent(llm_client=None).write_report(
            brief=brief_obj,
            plan=plan_obj,
            env=env,
            db=db,
            claims=pub_claim_objs,
            recommendations=pub_rec_objs,
            analysis_gaps=export_gaps,
            export_mode=export_mode,
            report_status=export_status,
        ).model_dump()

    pub_sections["written_report"] = pub_written_dict

    audit_path = env.write_text(
        f"exports/audit_trail_v{report_version}.json",
        audit_trail.model_dump_json(indent=2),
    )
    resolved_run_id = str(draft_payload.get("run_id") or audit_trail.run_id)
    pub_payload = {
        "run_id": resolved_run_id,
        "plan_version": plan_version,
        "report_version": report_version,
        "report_content_sha256": expected_report_sha256,
        "export_mode": export_mode,
        "report_status": export_status,
        "analysis_gaps": export_gaps,
        "brief": _export_brief_for_mode(brief_obj, export_mode),
        "report_sections": pub_sections,
        "written_report": pub_written_dict,
        "published_claims": [c.model_dump() for c in pub_claim_objs],
        "published_recommendations": [r.model_dump() for r in pub_rec_objs],
        "excluded_claim_ids": excluded_claim_ids,
    }
    pub_path = env.write_text(
        f"exports/published_report_v{report_version}.json",
        json.dumps(pub_payload, ensure_ascii=False, indent=2),
    )
    pub_xlsx_path = export_worksheets_xlsx(
        env,
        db,
        output_rel_path=f"exports/published_worksheets_v{report_version}.xlsx",
        run_id=resolved_run_id,
        brief_dict=brief_obj.model_dump(),
        plan_dict=plan_obj.model_dump(),
        report_version=report_version,
        export_mode=export_mode,
        only_publishable=True,
    )
    pub_docx_path = export_report_docx(
        env,
        db,
        output_rel_path=f"exports/published_report_v{report_version}.docx",
        run_id=resolved_run_id,
        brief_dict=brief_obj.model_dump(),
        plan_dict=plan_obj.model_dump(),
        plan_version=plan_version,
        report_version=report_version,
        report_content_sha256=expected_report_sha256,
        export_mode=export_mode,
        analysis_gaps=export_gaps,
        only_publishable=True,
        written_report=pub_written_dict,
    )
    pub_wb_path = export_workbench_html(
        env,
        db,
        output_rel_path=f"exports/published_workbench_v{report_version}.html",
        run_id=resolved_run_id,
        brief_dict=brief_obj.model_dump(),
        plan_version=plan_version,
        report_version=report_version,
        report_content_sha256=expected_report_sha256,
        export_mode=export_mode,
        report_status=export_status,
        analysis_gaps=export_gaps,
        isolation_meta=dict(draft_payload.get("isolation_meta") or {"backend_kind": env.backend_kind}),
        rewritten_prompt=rewritten_prompt,
        audit_trail=audit_trail.model_dump(),
        report_sections=pub_sections,
        plan_dict=plan_obj.model_dump(),
        xlsx_path=pub_xlsx_path,
        docx_path=pub_docx_path,
        only_publishable=True,
    )
    return {
        "published": True,
        "publish_rejected_reason": None,
        "audit_trail_path": str(audit_path),
        "published_report_path": str(pub_path),
        "published_workbench_path": str(pub_wb_path),
        "published_xlsx_path": str(pub_xlsx_path),
        "published_docx_path": str(pub_docx_path),
        "published_claim_ids": [c.claim_id for c in pub_claim_objs],
        "published_recommendation_ids": [r.rec_id for r in pub_rec_objs],
        "excluded_claim_ids": excluded_claim_ids,
    }
