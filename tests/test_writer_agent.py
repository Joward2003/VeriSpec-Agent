"""Tests for ReportWriterAgent templates, fallback prose, redaction, and illustrated outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from zipfile import ZipFile

from core.db import RunDatabase
from core.env import create_env_backend
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    EvidenceRecord,
    EvidenceSpan,
    ResearchBrief,
    ResearchPlan,
    VerificationStatus,
)
from core.writer_agent import (
    SCENARIO_WRITER_PROMPT_KEYS,
    ReportWriterAgent,
    extract_substantive_excerpt,
)
from workbench.exporter import DEFAULT_TEMPLATE_PATH
from workbench.office_exporter import export_report_docx


class _StubWriterLLM:
    """Deterministic stub mimicking StructuredLLMClient for ReportWriterAgent tests."""

    def __init__(self, *, should_fail: bool = False) -> None:
        self.active_provider = "openai:stub-writer"
        self.should_fail = should_fail
        self.calls: List[Dict[str, Any]] = []

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: Optional[list[Any]] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        assert tools is None
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
            }
        )
        if self.should_fail:
            raise RuntimeError("Simulated LLM outage")
        return {
            "title": "Xiaomi 15 vs OPPO Find X8 深度竞品分析报告",
            "subtitle": "中国大陆 4000-5000 元价位段 · 特性上线评估",
            "tags": ["手机行业", "特性上线评估", "Xiaomi 15"],
            "introduction": "在当前中国大陆存量竞争背景下，高刷 LTPO 与电池快充已成为核心决策锚点。\n\n本报告围绕官方首发价差与实测口碑展开严格溯源分析。",
            "sections": [
                {
                    "heading": "一、调研背景与对标样本界定",
                    "lead_paragraph": "本次锁定 Xiaomi 15 与 OPPO Find X8 作为直接对标基准。",
                    "subsections": [
                        {
                            "subheading": "1. 对标样本范围",
                            "paragraphs": ["两款机型均处于 4000-5000 元核心旗舰区间 [src_001]。"],
                            "bullet_points": ["**Xiaomi 15（锚点机型）**：官方首发 4499 元 [src_001]"],
                        }
                    ],
                    "chart_key": None,
                    "takeaway": "核心对标口径一致，可比性充分。",
                },
                {
                    "heading": "二、核心硬件与目标特性对比",
                    "lead_paragraph": "比较屏幕 LTPO、电池容量与快充规格水位。",
                    "subsections": [
                        {
                            "subheading": "1. 规格矩阵对比",
                            "paragraphs": ["双方均标配 120Hz LTPO 与大容量硅碳负极电池 [src_001]。"],
                            "bullet_points": ["**续航与快充**：5400mAh 配 90W 快充 [src_001]"],
                        }
                    ],
                    "chart_key": "battery_charging",
                    "takeaway": "硬件基础线高度接近，续航表现需看系统调度。",
                },
                {
                    "heading": "三、同口径定价策略与价差分析",
                    "lead_paragraph": "基于 12GB+256GB 官方首发口径测算实际价差。",
                    "subsections": [
                        {
                            "subheading": "1. 同版本价差格局",
                            "paragraphs": ["同版本价差直接决定转化阈值 [src_002]。"],
                            "bullet_points": ["**价差对比**：Xiaomi 15 起售价更具价格吸引力 [src_001]"],
                        }
                    ],
                    "chart_key": "price_comparison",
                    "takeaway": "价格带卡位合理。",
                },
                {
                    "heading": "四、重负载实测与口碑落差",
                    "lead_paragraph": "评估高负载场景下的温控与帧率稳定性。",
                    "subsections": [
                        {
                            "subheading": "1. 用户真实反馈",
                            "paragraphs": ["连续游戏后机身温度上升需结合温控策略优化 [src_002]。"],
                            "bullet_points": ["**正反例对照**：日常流畅但重载发热反馈仍需关注 [src_002]"],
                        }
                    ],
                    "chart_key": "voc_sentiment",
                    "takeaway": "需平衡性能释放与表面温控。",
                },
                {
                    "heading": "五、上线前验收建议与落地策略",
                    "lead_paragraph": "形成可执行的参数定版与压测验收标准。",
                    "subsections": [
                        {
                            "subheading": "1. 验收抓手",
                            "paragraphs": ["保留高规格硬件组合并深化重载散热调校。"],
                            "bullet_points": ["**[Keep] 维持 120Hz LTPO 与百瓦级别快充卖点**"],
                        }
                    ],
                    "chart_key": "spec_coverage",
                    "takeaway": "上线前应完成连续两小时游戏温控门禁验收。",
                },
            ],
            "conclusion": "综合来看，Xiaomi 15 具备扎实的配置与价格均衡性。\n\n后续应重点防范重负载场景温控体验短板。",
        }


def _seed_sample_run(tmp_path: Path, scenario: str = "feature_launch") -> tuple[Any, RunDatabase, ResearchBrief, ResearchPlan, list[AuditableClaim], list[ActionRecommendation]]:
    env = create_env_backend(f"writer_test_{scenario}", runs_root=tmp_path / "runs", env_backend="local")
    db = RunDatabase(env)
    env.write_text("snapshots/src_001.html", "<html><body>Xiaomi 15 规格</body></html>")
    env.write_text(
        "snapshots/src_001.txt",
        "Xiaomi 15 官方参数页标题\nXiaomi 15 12GB+256GB 官方首发价 4499 元，配备 120Hz LTPO OLED 屏幕与 5400mAh 电池、90W 快充。\n多核能效与日常温控表现均衡。",
    )
    env.write_text("snapshots/src_002.html", "<html><body>OPPO Find X8 评测</body></html>")
    env.write_text(
        "snapshots/src_002.txt",
        "OPPO Find X8 实测评测\nOPPO Find X8 12GB+256GB 官方首发价 4199 元，5630mAh 电池配 80W 快充；连续高负载游戏场景有轻微温升提示。",
    )
    ev1 = EvidenceRecord(
        evidence_id="src_001",
        sku_name="Xiaomi 15",
        source_type="official_spec",
        original_url="https://www.mi.com/xiaomi-15/specs",
        captured_at="2026-12-01T10:00:00Z",
        published_at="2026-11-01",
        snapshot_html_path="snapshots/src_001.html",
        plain_text_path="snapshots/src_001.txt",
        sha256="a" * 64,
        sensitivity="public",
    )
    ev2 = EvidenceRecord(
        evidence_id="src_002",
        sku_name="OPPO Find X8",
        source_type="lab_test",
        original_url="https://www.oppo.com/cn/find-x8",
        captured_at="2026-12-01T10:05:00Z",
        published_at="2026-11-02",
        snapshot_html_path="snapshots/src_002.html",
        plain_text_path="snapshots/src_002.txt",
        sha256="b" * 64,
        sensitivity="public",
    )
    db.save_evidence(ev1)
    db.save_evidence(ev2)
    for field, (val, unit) in {
        "price_cny": (4499, "CNY"),
        "ram_gb": (12, "GB"),
        "storage_gb": (256, "GB"),
        "display_refresh_hz": (120, "Hz"),
        "supports_ltpo": (True, "bool"),
        "battery_mah": (5400, "mAh"),
        "charging_w": (90, "W"),
    }.items():
        db.save_spec("Xiaomi 15", field, val, unit, "src_001", {"channel": "official"})
    for field, (val, unit) in {
        "price_cny": (4199, "CNY"),
        "ram_gb": (12, "GB"),
        "storage_gb": (256, "GB"),
        "display_refresh_hz": (120, "Hz"),
        "supports_ltpo": (True, "bool"),
        "battery_mah": (5630, "mAh"),
        "charging_w": (80, "W"),
    }.items():
        db.save_spec("OPPO Find X8", field, val, unit, "src_002", {"channel": "official"})
    brief = ResearchBrief(
        brief_id=f"br_{scenario}",
        our_product="Xiaomi 15",
        scenario=scenario,  # type: ignore[arg-type]
        target_market="中国大陆 4000-5000 元旗舰市场",
        target_users="注重性能与轻薄手感的换机用户",
        core_decision="评估同口径定价空间与续航快充体验竞争力",
        audience="产品评审会",
        constraints=["INTERNAL_MARGIN_TARGET_24PCT"],
    )
    plan = ResearchPlan(
        plan_version=1,
        brief_id=brief.brief_id,
        candidate_skus=[
            {"sku_name": "Xiaomi 15", "role": "我方锚点机型", "selection_reason": "核心待评估产品"},
            {"sku_name": "OPPO Find X8", "role": "直接替代竞品", "selection_reason": "同价位轻薄影像旗舰"},
        ],
        sub_questions=[{"id": "sq_spec", "question": "核心规格与价格对比"}],
        approved=True,
    )
    claims = [
        AuditableClaim(
            claim_id="claim_001",
            sub_question_id="sq_spec",
            claim_type="fact",
            claim_text="Xiaomi 15 12GB+256GB 官方首发价 4499 元，配备 120Hz LTPO 与 5400mAh 电池。",
            business_impact="明确同口径定价锚点。",
            evidence_spans=[
                EvidenceSpan(
                    evidence_id="src_001",
                    exact_quote="Xiaomi 15 12GB+256GB 官方首发价 4499 元，配备 120Hz LTPO OLED 屏幕与 5400mAh 电池、90W 快充。",
                    dom_locator="body > p:nth-child(1)",
                )
            ],
            verification=VerificationStatus(
                source_exists=True,
                quote_exact_match=True,
                semantic_support="supported",
                human_review="approved",
            ),
        )
    ]
    recs = [
        ActionRecommendation(
            rec_id="rec_001",
            action_tag="Keep",
            recommendation_text="保留 120Hz LTPO 与 90W 快充规格，重点优化重载游戏温控",
            supporting_claim_ids=["claim_001"],
            expected_benefit="守住同价位核心体验感知",
            tradeoffs="散热铜箔与温控调度需投入调校工时",
            validation_conditions="连续 2 小时重载场景机身最高温低于 43℃",
            publishable=True,
        )
    ]
    return env, db, brief, plan, claims, recs


def test_extract_substantive_excerpt_skips_short_title_line(tmp_path: Path) -> None:
    env, db, *_ = _seed_sample_run(tmp_path)
    ev = db.get_evidence("src_001")
    assert ev is not None
    excerpt = extract_substantive_excerpt(env, ev, max_chars=500)
    assert "Xiaomi 15 官方参数页标题" not in excerpt
    assert "4499 元" in excerpt
    assert "多核能效与日常温控表现均衡" in excerpt


def test_writer_agent_uses_scenario_prompts_with_stub_llm_and_falls_back(tmp_path: Path) -> None:
    for scenario, expected_key in SCENARIO_WRITER_PROMPT_KEYS.items():
        env, db, brief, plan, claims, recs = _seed_sample_run(tmp_path / scenario, scenario=scenario)
        stub = _StubWriterLLM()
        agent = ReportWriterAgent(llm_client=stub)
        wr = agent.write_report(
            brief=brief,
            plan=plan,
            env=env,
            db=db,
            claims=claims,
            recommendations=recs,
            analysis_gaps=[],
        )
        assert wr.template_id == expected_key
        assert wr.writer_provider == "openai:stub-writer"
        assert len(wr.sections) == 5
        assert len(wr.toc) == 5
        assert "## 本文目录" in wr.markdown
        assert "## 引言" in wr.markdown
        assert "## 结语" in wr.markdown
        assert len(stub.calls) == 1
        assert "SPEC" not in stub.calls[0]["system_prompt"] or "VeriSpec" in stub.calls[0]["system_prompt"]

        # Simulate LLM failure -> deterministic fallback tailored to scenario
        failing_agent = ReportWriterAgent(llm_client=_StubWriterLLM(should_fail=True))
        wr_fb = failing_agent.write_report(
            brief=brief,
            plan=plan,
            env=env,
            db=db,
            claims=claims,
            recommendations=recs,
            analysis_gaps=[],
        )
        assert wr_fb.writer_provider == "deterministic_fallback"
        assert wr_fb.template_id == expected_key
        assert len(wr_fb.sections) == 5
        assert "Xiaomi 15" in wr_fb.markdown
        if scenario == "new_product_pitch":
            assert "卡诺" in wr_fb.markdown
        elif scenario == "post_launch_review":
            assert "待补充内部数据缺口" in wr_fb.markdown


def test_writer_agent_no_usable_evidence_and_external_redaction_in_docx(tmp_path: Path) -> None:
    env, db, brief, plan, claims, recs = _seed_sample_run(tmp_path)
    agent = ReportWriterAgent(llm_client=None)

    # No usable evidence returns safe diagnostic without inventing prices
    diag = agent.write_report(
        brief=brief,
        plan=plan,
        env=env,
        db=db,
        claims=[],
        recommendations=[],
        analysis_gaps=["未检索到有效信源"],
        report_status="no_usable_evidence",
    )
    assert "信源缺口诊断" in diag.title
    assert len(diag.sections) >= 4

    # External demo redaction removes brief constraints from written report AND docx
    wr_ext = agent.write_report(
        brief=brief,
        plan=plan,
        env=env,
        db=db,
        claims=claims,
        recommendations=recs,
        analysis_gaps=[],
        export_mode="external_demo",
    )
    assert "INTERNAL_MARGIN_TARGET_24PCT" not in wr_ext.markdown
    for c in claims:
        db.save_claim(c)
    docx_path = export_report_docx(
        env,
        db,
        output_rel_path="exports/test_written.docx",
        run_id="writer_test_docx",
        brief_dict=brief.model_dump(),
        plan_dict=plan.model_dump(),
        plan_version=1,
        report_version=1,
        report_content_sha256="abc123def456",
        export_mode="external_demo",
        written_report=wr_ext.model_dump(),
    )
    with ZipFile(docx_path, "r") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        assert "本文目录" in doc_xml
        assert "引言" in doc_xml
        assert "结语" in doc_xml
        assert "word/media/chart1.png" in zf.namelist()
        assert "INTERNAL_MARGIN_TARGET_24PCT" not in doc_xml

    tpl_text = DEFAULT_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "written-article-box" in tpl_text
    assert "buildChartSvgHtml" in tpl_text
    assert json.dumps("price_comparison") in tpl_text
