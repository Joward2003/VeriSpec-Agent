"""P0 pilot runner: produces a minimal auditable review package from fixed snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, TypedDict

from core.calculator import compute_sku_price_diff, compute_within_sample_support
from core.db import RunDatabase
from core.env import LocalIsolatedEnv
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    EvidenceRecord,
    EvidenceSpan,
    ResearchBrief,
)
from core.verifier import evaluate_recommendation_gate, verify_claim_level1


class PilotSource(TypedDict):
    evidence_id: str
    source_type: Literal["official_spec", "lab_test", "ecommerce_review", "community_post", "internal_doc"]
    sku_name: str
    url: str
    sensitivity: Literal["public", "licensed", "internal_only"]
    text: str


def _wrap_snapshot_html(evidence_id: str, url: str, captured_at: str, body_html: str) -> str:
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'></head><body>"
        f"<div style='background:#f3f4f6;padding:8px;font-size:12px;border-bottom:1px solid #d1d5db;'>"
        f"<strong>SpecAudit 溯源快照</strong> | ID: {evidence_id} | URL: {url} | 抓取时间: {captured_at}"
        f"</div><main>{body_html}</main></body></html>"
    )


def run_p0_pilot(runs_root: Path | str = "data/runs", run_id: str = "p0_pilot_001") -> Path:
    """Execute the P0 pilot end-to-end inside an isolated run workspace."""
    env = LocalIsolatedEnv(run_id=run_id, runs_root=runs_root)
    db = RunDatabase(env)

    brief = ResearchBrief(
        brief_id="brief_p0_001",
        our_product="本品 Nova-X（拟上线 120Hz 高刷稳帧模式）",
        scenario="feature_launch",
        target_market="CN 3500-4500 元价位段",
        target_users="重度手游与日常影音用户",
        core_decision="评估 120Hz 高刷模式上线优先级及散热稳帧验收边界",
        audience="产品上线评审会（PM / MI / 研发）",
    )

    comparable = {
        "region": "CN",
        "channel": "official_store",
        "price_type": "launch",
        "date": "2026-11-01",
    }

    fixtures: list[PilotSource] = [
        {
            "evidence_id": "src_001",
            "source_type": "official_spec",
            "sku_name": "CN_PhoneA_12_256",
            "url": "https://example.invalid/phone-a/specs",
            "sensitivity": "public",
            "text": "PhoneA 12+256G 官方首发价 3999 元，搭载 6.78 英寸 120Hz LTPO 直屏，5500mAh 电池。",
        },
        {
            "evidence_id": "src_002",
            "source_type": "official_spec",
            "sku_name": "CN_PhoneA_16_512",
            "url": "https://example.invalid/phone-a/specs-512",
            "sensitivity": "public",
            "text": "PhoneA 16+512G 官方首发价 4499 元，同样搭载 120Hz LTPO 直屏。",
        },
        {
            "evidence_id": "src_003",
            "source_type": "ecommerce_review",
            "sku_name": "CN_PhoneA_12_256",
            "url": "https://example.invalid/phone-a/reviews",
            "sensitivity": "public",
            "text": "用户实测反馈：开启 120Hz 高刷玩大型 3D 游戏 30 分钟后机身明显发热，并出现掉帧波动。",
        },
        {
            "evidence_id": "src_004",
            "source_type": "community_post",
            "sku_name": "CN_PhoneB_12_256",
            "url": "https://example.invalid/phone-b/post-99",
            "sensitivity": "public",
            "text": "今天户外阳光下拍照感觉手机有点热。",
        },
        {
            "evidence_id": "src_005",
            "source_type": "internal_doc",
            "sku_name": "CN_NovaX_internal",
            "url": "internal://pm/novax-thermal-target",
            "sensitivity": "internal_only",
            "text": "内部立项约束：Nova-X 首版上线要求连续游戏 30 分钟帧率抖动不超过 3fps。",
        },
        {
            "evidence_id": "src_006",
            "source_type": "official_spec",
            "sku_name": "CN_PhoneB_12_256",
            "url": "https://example.invalid/phone-b/specs",
            "sensitivity": "public",
            "text": "PhoneB 12+256G 官方首发价 3899 元，搭载 6.7 英寸 120Hz LTPO 自适应屏幕。",
        },
        {
            "evidence_id": "src_007",
            "source_type": "official_spec",
            "sku_name": "CN_PhoneC_12_256",
            "url": "https://example.invalid/phone-c/specs",
            "sensitivity": "public",
            "text": "PhoneC 12+256G 官方首发价 3799 元，搭载 6.67 英寸 120Hz LTPS 直屏（不支持 LTPO 自适应刷新率）。",
        },
    ]

    captured_at = "2026-11-25T12:00:00Z"
    for item in fixtures:
        html = _wrap_snapshot_html(
            item["evidence_id"], item["url"], captured_at, f"<p>{item['text']}</p>"
        )
        paths = env.save_snapshot_pair(item["evidence_id"], html, item["text"])
        record = EvidenceRecord(
            evidence_id=item["evidence_id"],
            source_type=item["source_type"],
            sku_name=item["sku_name"],
            region="CN",
            channel="official_store",
            price_type="launch",
            captured_at=captured_at,
            original_url=item["url"],
            sha256=paths["sha256"],
            snapshot_html_path=paths["snapshot_html_path"],
            plain_text_path=paths["plain_text_path"],
            sensitivity=item["sensitivity"],
        )
        db.save_evidence(record)

    ws_price = compute_sku_price_diff(
        worksheet_id="ws_001",
        sku_a={
            "sku_name": "CN_PhoneA_12_256",
            "price_cny": 3999,
            "ram_gb": 12,
            "storage_gb": 256,
            "evidence_id": "src_001",
            "comparable_conditions": comparable,
        },
        sku_b={
            "sku_name": "CN_PhoneA_16_512",
            "price_cny": 4499,
            "ram_gb": 16,
            "storage_gb": 512,
            "evidence_id": "src_002",
            "comparable_conditions": comparable,
        },
    )
    ws_ltpo = compute_within_sample_support(
        worksheet_id="ws_002",
        feature_name="120hz_ltpo",
        sku_records=[
            {"sku_name": "CN_PhoneA_12_256", "value": True, "evidence_id": "src_001"},
            {"sku_name": "CN_PhoneB_12_256", "value": True, "evidence_id": "src_006"},
            {"sku_name": "CN_PhoneC_12_256", "value": False, "evidence_id": "src_007"},
        ],
        comparable_conditions=comparable,
    )
    db.save_worksheet(ws_price)
    db.save_worksheet(ws_ltpo)

    claims = [
        AuditableClaim(
            claim_id="claim_001",
            sub_question_id="sq_spec",
            claim_type="fact",
            claim_text="竞品 PhoneA 12+256G 官方首发价为 3999 元，配备 120Hz LTPO 屏幕与 5500mAh 电池。",
            business_impact="明确同价位核心对照机型的屏幕与续航基准线。",
            evidence_spans=[
                EvidenceSpan(
                    evidence_id="src_001",
                    exact_quote="PhoneA 12+256G 官方首发价 3999 元，搭载 6.78 英寸 120Hz LTPO 直屏，5500mAh 电池。",
                    dom_locator="main > p:nth-child(1)",
                )
            ],
        ),
        AuditableClaim(
            claim_id="claim_002",
            sub_question_id="sq_price",
            claim_type="metric",
            claim_text="同渠道首发价口径下，PhoneA 16+512G 较 12+256G 版本总价差为 500 元（多变量同时变化，不单归因于存储）。",
            business_impact="为本品高配 SKU 定价梯度提供可控参考。",
            worksheet_id="ws_001",
            evidence_spans=[
                EvidenceSpan(
                    evidence_id="src_001",
                    exact_quote="PhoneA 12+256G 官方首发价 3999 元",
                    dom_locator="main > p:nth-child(1)",
                ),
                EvidenceSpan(
                    evidence_id="src_002",
                    exact_quote="PhoneA 16+512G 官方首发价 4499 元",
                    dom_locator="main > p:nth-child(1)",
                ),
            ],
        ),
        AuditableClaim(
            claim_id="claim_003",
            sub_question_id="sq_gap",
            claim_type="inference",
            claim_text="用户报告在开启 120Hz 高刷玩大型 3D 游戏 30 分钟后出现明显发热与掉帧，提示高刷稳帧仍存在体验落差风险。",
            business_impact="本品高刷模式上线前应将 30 分钟重负载温控与稳帧纳入必测验收项。",
            limitations_and_counterexamples=["当前仅基于单条典型用户反馈，尚缺去重后首月总样本分母，不可外推为高频发生率。"],
            evidence_spans=[
                EvidenceSpan(
                    evidence_id="src_003",
                    exact_quote="开启 120Hz 高刷玩大型 3D 游戏 30 分钟后机身明显发热，并出现掉帧波动。",
                    dom_locator="main > p:nth-child(1)",
                )
            ],
        ),
        AuditableClaim(
            claim_id="claim_004",
            sub_question_id="sq_gap",
            claim_type="inference",
            claim_text="全行业所有 120Hz 高刷手机在任何场景下都会高频严重发热。",
            business_impact="若该趋势成立，本品可评估在首版默认限制高刷触发场景或延后上线高刷模式。",
            limitations_and_counterexamples=[],
            evidence_spans=[
                EvidenceSpan(
                    evidence_id="src_004",
                    exact_quote="今天户外阳光下拍照感觉手机有点热。",
                    dom_locator="main > p:nth-child(1)",
                )
            ],
        ),
    ]

    verified_claims = []
    for c in claims:
        vc = verify_claim_level1(c, db, env)
        db.save_claim(vc)
        verified_claims.append(vc)

    claims_by_id = {c.claim_id: c for c in verified_claims}
    rec = evaluate_recommendation_gate(
        ActionRecommendation(
            rec_id="rec_001",
            action_tag="Improve",
            recommendation_text="本品 120Hz 模式首版上线前需补充 30 分钟重负载稳帧与温控验收。",
            supporting_claim_ids=["claim_001", "claim_003"],
            expected_benefit="避免重走竞品“高刷参数领先但游戏掉帧”的口碑落差。",
            tradeoffs="可能略微保守限制峰值亮度或功耗策略。",
            validation_conditions="完成 30 分钟重负载连续帧率与机身背温实测。",
        ),
        claims_by_id,
    )
    db.save_recommendation(rec)

    db.export_evidence_registry("exports/evidence_registry.json", external_demo=False)
    db.export_evidence_registry("exports/evidence_registry_public.json", external_demo=True)

    answer_key = {
        "run_id": run_id,
        "expected_rejected_claims": [
            {
                "claim_id": "claim_004",
                "reason": "单条户外拍照发热帖子既未提及 120Hz 高刷，也无去重分母与跨品牌样本支撑“全行业高频严重发热”的推断。",
            }
        ],
    }
    env.write_text(
        "exports/p0_eval_answer_key.json",
        json.dumps(answer_key, ensure_ascii=False, indent=2),
    )

    review_pack = {
        "run_id": run_id,
        "brief": brief.model_dump(),
        "worksheets": [ws_price.model_dump(), ws_ltpo.model_dump()],
        "claims": [c.model_dump() for c in verified_claims],
        "recommendations": [rec.model_dump()],
    }
    return env.write_text(
        "exports/p0_review_pack.json",
        json.dumps(review_pack, ensure_ascii=False, indent=2),
    )


if __name__ == "__main__":
    out_path = run_p0_pilot()
    print(f"P0 pilot review pack generated at: {out_path}")
