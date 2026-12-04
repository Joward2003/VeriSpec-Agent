"""P2a end-to-end demo: isolated sandbox collection/parsing, strict VOC denominator scope, and L2 Auditor."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from langgraph.types import Command

from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from scripts.run_p1_e2e import default_p1_source_targets


def p2a_source_targets() -> List[Dict[str, Any]]:
    """Expand P1 targets with in-window jd_mall reviews, out-of-window review, and other-SKU review."""
    base = [t for t in default_p1_source_targets() if t["evidence_id"] != "src_005"]
    reviews = [
        (
            "src_005",
            "ecommerce_review",
            "CN_PhoneA_12_256",
            "jd_mall",
            "2026-11-05",
            "[author:u_01] 开启 120Hz 高刷玩大型 3D 游戏 30 分钟后机身明显发热，并出现掉帧波动。\n"
            "[author:u_01] 开启 120Hz 高刷玩大型 3D 游戏 30 分钟后机身明显发热，并出现掉帧波动。",
        ),
        (
            "src_007",
            "ecommerce_review",
            "CN_PhoneA_12_256",
            "jd_mall",
            "2026-11-08",
            "[author:u_02] 120Hz 高刷打游戏半小时机身发烫并锁帧掉帧。",
        ),
        (
            "src_008",
            "ecommerce_review",
            "CN_PhoneA_12_256",
            "jd_mall",
            "2026-11-10",
            "[author:u_03] 开 120Hz 高刷玩游戏帧率非常稳定，机身只是微温，温控正常。",
        ),
        (
            "src_009",
            "ecommerce_review",
            "CN_PhoneA_12_256",
            "jd_mall",
            "2026-11-12",
            "[author:u_04] 日常刷信息流很流畅，外观手感不错。",
        ),
        (
            "src_010",
            "ecommerce_review",
            "CN_PhoneA_12_256",
            "jd_mall",
            "2026-11-14",
            "[author:u_05] 包装完好，物流很快，电池一天够用。",
        ),
        # Out-of-window December review (must be excluded from Nov first-month denominator):
        (
            "src_012",
            "ecommerce_review",
            "CN_PhoneA_12_256",
            "jd_mall",
            "2026-12-20",
            "[author:u_99] 12月追评：开启 120Hz 高刷玩游戏严重发热掉帧。",
        ),
        # Different SKU review (must be excluded from PhoneA denominator):
        (
            "src_013",
            "ecommerce_review",
            "CN_PhoneB_12_256",
            "jd_mall",
            "2026-11-15",
            "[author:u_88] PhoneB 开启 120Hz 高刷玩游戏也会发热掉帧。",
        ),
    ]
    for ev_id, stype, sku, channel, pub_at, body in reviews:
        base.append(
            {
                "evidence_id": ev_id,
                "source_type": stype,
                "sku_name": sku,
                "original_url": f"https://example.invalid/reviews/{ev_id}",
                "sensitivity": "public",
                "channel": channel,
                "published_at": pub_at,
                "raw_html": f"<html><body><p>{body.replace(chr(10), '</p><p>')}</p></body></html>",
            }
        )
    return base


def run_p2a_demo(
    runs_root: Path | str = "data/runs",
    run_id: str = "p2a_demo_001",
    env_backend: str = "sandbox",
) -> Dict[str, Any]:
    env = create_env_backend(run_id=run_id, runs_root=runs_root, env_backend=env_backend)
    config = {"configurable": {"thread_id": run_id}}
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver)
        graph.invoke(
            {
                "run_id": run_id,
                "runs_root": str(runs_root),
                "env_backend": env_backend,
                "brief": {
                    "our_product": "本品 Nova-X（拟上线 120Hz 高刷稳帧模式）",
                    "scenario": "feature_launch",
                    "core_decision": "评估高刷重负载口碑落差率与反例边界",
                },
                "source_targets": p2a_source_targets(),
                "voc_min_denominator_for_rate": 5,
                "voc_sample_scope": {
                    "sku_names": ["CN_PhoneA_12_256"],
                    "platforms": ["jd_mall"],
                    "published_after": "2026-11-01",
                    "published_before": "2026-11-30",
                    "window_label": "上市首月30天",
                    "allowed_sensitivities": ["public", "licensed"],
                },
                "pending_clues": [
                    {
                        "clue_id": "clue_in_01",
                        "sub_question_id": "sq_gap",
                        "description": "补充已入选机型首月社区长测对比评论以校验是否有相反体验",
                        "supplemental_targets": [
                            {
                                "evidence_id": "src_011",
                                "source_type": "community_post",
                                "sku_name": "CN_PhoneA_12_256",
                                "region": "CN",
                                "original_url": "https://example.invalid/community/011",
                                "sensitivity": "public",
                                "channel": "coolapk",
                                "published_at": "2026-11-15",
                                "raw_html": "<html><body><p>[author:u_06] 空调房开启 120Hz 高刷玩游戏稳帧流畅，机身不烫。</p></body></html>",
                            }
                        ],
                    },
                    # Unlabeled out-of-scope clue (omits 'scope', proposes unselected European SKU):
                    {
                        "clue_id": "clue_unlabeled_eu",
                        "sub_question_id": "sq_gap",
                        "description": "顺便抓取欧洲版 EU_PhoneA_12_256 论坛评论",
                        "incremental_value": "评估海外跨区口碑",
                        "supplemental_targets": [
                            {
                                "evidence_id": "src_eu_99",
                                "source_type": "community_post",
                                "sku_name": "EU_PhoneA_12_256",
                                "original_url": "https://example.invalid/eu/099",
                                "sensitivity": "public",
                                "raw_html": "<html><body><p>EU model gets warm.</p></body></html>",
                            }
                        ],
                    },
                ],
            },
            config=config,
        )
        s2 = graph.invoke(Command(resume={"approved": True}), config=config)
        final: Dict[str, Any] = graph.invoke(
            Command(
                resume={
                    "reviewer_name": "mi_p2a_reviewer",
                    "report_content_sha256": s2["report_content_sha256"],
                    "export_mode": "internal_review",
                    "decisions": {
                        cid: {"status": "approved", "comment": "分母与反例均已核实"}
                        for cid in s2["claim_ids"]
                    },
                }
            ),
            config=config,
        )
        return final
    finally:
        conn.close()


if __name__ == "__main__":
    res = run_p2a_demo()
    print(f"P2a published report: {res['published_report_path']}")
    print(f"P2a audit trail: {res['audit_trail_path']}")
