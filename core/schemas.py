"""Core Pydantic v2 data contracts for SpecAudit-Agent (v2.1)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

ResearchScenario = Literal["feature_launch", "new_product_pitch", "post_launch_review"]


class ErrorTrace(BaseModel):
    """SWE-agent style paired error memory entry (faulty code/args + real stderr)."""

    attempt: int
    failed_code_or_args: str
    exit_code: Optional[int] = None
    truncated_stderr: str
    error_fingerprint: str


class EvidenceRecord(BaseModel):
    """Immutable provenance record for a captured snapshot or authorized internal doc."""

    evidence_id: str
    source_type: Literal[
        "official_spec",
        "lab_test",
        "ecommerce_review",
        "community_post",
        "internal_doc",
    ]
    sku_name: str
    product_version: Optional[str] = None
    region: str = "CN"
    channel: str = "official"
    price_type: Optional[Literal["launch", "regular", "promo"]] = None
    published_at: Optional[str] = None
    captured_at: str
    original_url: str
    sha256: str
    snapshot_html_path: str
    plain_text_path: str
    sensitivity: Literal["public", "licensed", "internal_only"]
    capture_status: Literal["complete", "partial", "failed"] = "complete"


class EvidenceSpan(BaseModel):
    """Bound source ID, exact quote, and DOM/text locator."""

    evidence_id: str
    exact_quote: str
    dom_locator: str
    quote_verified: bool = False


class CalculationWorksheet(BaseModel):
    """Deterministic calculation worksheet backing metric claims."""

    worksheet_id: str
    metric_name: str
    comparable_conditions: Dict[str, str]
    formula: str
    unit: str
    denominator: Optional[int] = None
    input_records: List[Dict[str, Any]]
    result: Any
    script_source: Optional[str] = None
    script_exit_code: Optional[int] = None
    attribution_note: Optional[str] = None
    # Program-generated quantitative sentence. Metric claims must embed it verbatim;
    # the LLM only writes the surrounding interpretation and business impact.
    canonical_statement: Optional[str] = None


class AuditVerdict(BaseModel):
    """Structured verdict produced by the context-isolated Level 2 Auditor sub-agent."""

    claim_id: str
    semantic_support: Literal["supported", "partial", "unsupported"]
    comparison_consistent: bool
    counterexample_checked: bool
    script_audit_passed: Optional[bool] = None
    audit_notes: str
    required_fix: Optional[str] = None


class VerificationStatus(BaseModel):
    """Three-tier verification status for a single claim."""

    # Level 1: Deterministic Python checks (never populated by LLM)
    source_exists: bool = False
    quote_exact_match: bool = False
    numeric_consistent: Literal["pass", "fail", "not_applicable"] = "not_applicable"
    level1_errors: List[str] = Field(default_factory=list)

    # Level 2: Context-isolated Auditor sub-agent
    semantic_support: Literal["supported", "partial", "unsupported", "pending"] = "pending"
    comparison_consistent: bool = False
    counterexample_checked: bool = False
    verifier_notes: Optional[str] = None

    # Level 3: Human MI/PM review
    human_review: Literal["pending", "approved", "rejected", "revision_requested"] = "pending"
    reviewer_comment: Optional[str] = None
    reviewed_at: Optional[str] = None


class AuditableClaim(BaseModel):
    """Smallest independently verifiable analytical claim."""

    claim_id: str
    claim_version: int = 1
    sub_question_id: str
    claim_type: Literal["fact", "metric", "inference"]
    claim_text: str
    business_impact: str
    evidence_spans: List[EvidenceSpan] = Field(default_factory=list)
    worksheet_id: Optional[str] = None
    limitations_and_counterexamples: List[str] = Field(default_factory=list)
    rewrite_count: int = 0
    error_memory: List[ErrorTrace] = Field(default_factory=list)
    verification: VerificationStatus = Field(default_factory=VerificationStatus)


class ActionRecommendation(BaseModel):
    """Actionable product decision recommendation gated by supporting claims."""

    rec_id: str
    action_tag: Literal["Keep", "Improve", "Avoid", "Investigate"]
    recommendation_text: str
    supporting_claim_ids: List[str]
    expected_benefit: str
    tradeoffs: str
    validation_conditions: str
    publishable: bool = False


class AuditTrailExport(BaseModel):
    """Offline review export bound to a specific report version hash."""

    run_id: str
    plan_version: int
    report_version: int
    report_content_sha256: str
    export_mode: Literal["internal_review", "external_demo"]
    reviewer_name: Optional[str] = None
    reviewed_at: Optional[str] = None
    claim_decisions: List[Dict[str, Any]]
    audit_note: str = (
        "普通离线审阅记录用于过程追溯；如需身份认证或防抵赖数字签名，须另接入服务端认证与签名体系。"
    )


class ResearchBrief(BaseModel):
    """Business starting point centered on our own product."""

    brief_id: str
    our_product: str
    scenario: ResearchScenario
    target_market: str
    target_users: str
    core_decision: str
    audience: str
    constraints: List[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    """Confirmed analysis plan with explicit comparable conditions and budgets."""

    plan_version: int = 1
    brief_id: str
    candidate_skus: List[Dict[str, str]]
    sub_questions: List[Dict[str, Any]]
    approved: bool = False


class ClarificationQuestion(BaseModel):
    """Interactive clarification question surfaced when user intent is ambiguous."""

    field: str
    question: str
    options: List[str] = Field(default_factory=list)
    allow_custom: bool = True


class IntentRecognitionResult(BaseModel):
    """Structured LLM/heuristic intent classification and SWE-agent prompt rewrite output."""

    our_product: Optional[str] = None
    scenario: Optional[ResearchScenario] = None
    core_decision: Optional[str] = None
    target_market: str = "目标价位段市场"
    target_users: str = "主流换机用户"
    audience: str = "产品评审会（PM / MI）"
    candidate_skus: List[str] = Field(default_factory=list)
    focus_metrics: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    rewritten_prompt: str = ""
    needs_clarification: bool = False
    clarification_reason: str = ""
    clarification_questions: List[ClarificationQuestion] = Field(default_factory=list)
    confidence: float = 0.0
    provider_used: str = "fallback"
    reasoning_content: str = ""


class AuthoritativeSourceHit(BaseModel):
    """Candidate source returned by authoritative domain search before sandboxed fetch."""

    sku_name: str
    source_type: Literal["spec", "price", "review"]
    title: str
    url: str
    domain: str
    tier: str
    trust_score: float = 1.0
    published_at: str = ""
    snippet: str = ""
    channel: str = "official"
    price_type: str = "launch_msrp"
    sensitivity: Literal["public", "internal_only"] = "public"
    snapshot_text: Optional[str] = None
    voc_entries: List[Dict[str, Any]] = Field(default_factory=list)


ChartKey = Literal["price_comparison", "battery_charging", "spec_coverage", "voc_sentiment"]


class ReportSubsection(BaseModel):
    """Structured subsection inside an editorial chapter of WrittenReport."""

    subheading: str
    paragraphs: List[str] = Field(default_factory=list)
    bullet_points: List[str] = Field(default_factory=list)


class ReportChapter(BaseModel):
    """Numbered analytical chapter of WrittenReport."""

    heading: str
    lead_paragraph: str
    subsections: List[ReportSubsection] = Field(default_factory=list)
    chart_key: Optional[ChartKey] = None
    takeaway: str = ""


class WrittenReport(BaseModel):
    """Complete long-form written Chinese competitive research report."""

    title: str
    subtitle: str = ""
    scenario: ResearchScenario
    tags: List[str] = Field(default_factory=list)
    published_at: str = ""
    toc: List[str] = Field(default_factory=list)
    introduction: str
    sections: List[ReportChapter] = Field(default_factory=list)
    conclusion: str = ""
    writer_provider: str = "deterministic_fallback"
    template_id: str = ""
    markdown: str = ""


