"""P1 end-to-end runner demonstrating LangGraph HITL interrupts, restart recovery, and L1 gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from langgraph.types import Command

from core.env import LocalIsolatedEnv
from core.graph import build_specaudit_graph, create_sqlite_checkpointer


def default_p1_source_targets() -> List[Dict[str, Any]]:
    """Deterministic fixture HTML pages matching the P0/P1 smartphone feature-launch task."""
    return [
        {
            "evidence_id": "src_001",
            "source_type": "official_spec",
            "sku_name": "CN_PhoneA_12_256",
            "original_url": "https://example.invalid/phone-a/12-256",
            "sensitivity": "public",
            "price_type": "launch",
            "raw_html": (
                "<html><body><script>alert('xss')</script>"
                "<p>PhoneA 12+256G 官方首发价 3999 元，搭载 6.78 英寸 120Hz LTPO 直屏，5500mAh 电池，100W快充。</p>"
                "</body></html>"
            ),
        },
        {
            "evidence_id": "src_002",
            "source_type": "official_spec",
            "sku_name": "CN_PhoneA_16_512",
            "original_url": "https://example.invalid/phone-a/16-512",
            "sensitivity": "public",
            "price_type": "launch",
            "raw_html": (
                "<html><body>"
                "<p>PhoneA 16+512G 官方首发价 4499 元，同样搭载 120Hz LTPO 直屏。</p>"
                "</body></html>"
            ),
        },
        {
            "evidence_id": "src_003",
            "source_type": "official_spec",
            "sku_name": "CN_PhoneB_12_256",
            "original_url": "https://example.invalid/phone-b/specs",
            "sensitivity": "public",
            "price_type": "launch",
            "raw_html": (
                "<html><body>"
                "<p>PhoneB 12+256G 官方首发价 3899 元，搭载 6.7 英寸 120Hz LTPO 自适应屏幕。</p>"
                "</body></html>"
            ),
        },
        {
            "evidence_id": "src_004",
            "source_type": "official_spec",
            "sku_name": "CN_PhoneC_12_256",
            "original_url": "https://example.invalid/phone-c/specs",
            "sensitivity": "public",
            "price_type": "launch",
            "raw_html": (
                "<html><body>"
                "<p>PhoneC 12+256G 官方首发价 3799 元，搭载 6.67 英寸 120Hz LTPS 直屏（不支持 LTPO 自适应刷新率）。</p>"
                "</body></html>"
            ),
        },
        {
            "evidence_id": "src_005",
            "source_type": "ecommerce_review",
            "sku_name": "CN_PhoneA_12_256",
            "original_url": "https://example.invalid/phone-a/reviews",
            "sensitivity": "public",
            "raw_html": (
                "<html><body>"
                "<p>用户实测反馈：开启 120Hz 高刷玩大型 3D 游戏 30 分钟后机身明显发热，并出现掉帧波动。</p>"
                "</body></html>"
            ),
        },
        {
            "evidence_id": "src_006",
            "source_type": "internal_doc",
            "sku_name": "CN_NovaX_internal",
            "original_url": "internal://pm/novax-thermal-target",
            "sensitivity": "internal_only",
            "raw_html": (
                "<html><body>"
                "<p>内部立项约束：Nova-X 首版上线要求连续游戏 30 分钟帧率抖动不超过 3fps。</p>"
                "</body></html>"
            ),
        },
    ]


def run_p1_demo(runs_root: Path | str = "data/runs", run_id: str = "p1_demo_001") -> Dict[str, Any]:
    """Run P1 end-to-end with a simulated process restart across the plan-approval interrupt."""
    env = LocalIsolatedEnv(run_id=run_id, runs_root=runs_root)
    config = {"configurable": {"thread_id": run_id}}

    # Phase 1: run until plan_approval interrupt, then close SQLite to simulate process exit.
    saver1, conn1 = create_sqlite_checkpointer(env)
    try:
        graph1 = build_specaudit_graph(checkpointer=saver1)
        state1 = graph1.invoke(
            {
                "run_id": run_id,
                "runs_root": str(runs_root),
                "brief": {
                    "our_product": "本品 Nova-X（拟上线 120Hz 高刷稳帧模式）",
                    "scenario": "feature_launch",
                    "core_decision": "评估 120Hz 高刷模式上线优先级及散热稳帧验收边界",
                },
                "source_targets": default_p1_source_targets(),
            },
            config=config,
        )
        assert "__interrupt__" in state1
    finally:
        conn1.close()

    # Phase 2: fresh checkpointer & compiled graph (simulated restart), confirm plan -> reach human_review.
    saver2, conn2 = create_sqlite_checkpointer(env)
    try:
        graph2 = build_specaudit_graph(checkpointer=saver2)
        state2 = graph2.invoke(Command(resume={"approved": True}), config=config)
        assert "__interrupt__" in state2
        sha = state2["report_content_sha256"]

        # Phase 3: complete Level 3 human approval -> publish final report + audit trail.
        final_state: Dict[str, Any] = graph2.invoke(
            Command(
                resume={
                    "reviewer_name": "mi_lead_01",
                    "report_content_sha256": sha,
                    "export_mode": "internal_review",
                    "decisions": {
                        cid: {"status": "approved", "comment": "原文与底稿复算一致"}
                        for cid in state2["claim_ids"]
                    },
                }
            ),
            config=config,
        )
        return final_state
    finally:
        conn2.close()


if __name__ == "__main__":
    result = run_p1_demo()
    print(f"P1 published report: {result['published_report_path']}")
    print(f"P1 audit trail: {result['audit_trail_path']}")
