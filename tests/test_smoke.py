"""Run the public graph from a concrete research request to a published artifact."""

import json
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, call, patch

import pytest
from langgraph.types import Command

from core.env import LocalIsolatedEnv
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.llm import LLMConfig, StructuredLLMClient
from scripts.run_p1_e2e import default_p1_source_targets

pytestmark = pytest.mark.smoke


def test_research_to_published_report(tmp_path: Path) -> None:
    run_id = "smoke"
    env = LocalIsolatedEnv(run_id, runs_root=tmp_path)
    targets = default_p1_source_targets()[:2]
    skus = ["PhoneA 基础版", "PhoneA 高配版"]
    for target, sku in zip(targets, skus, strict=True):
        target["sku_name"] = sku
    html_by_url = {target["original_url"]: target.pop("raw_html") for target in targets}
    request = "对比 PhoneA 两个版本的官方首发价差和 120Hz LTPO"
    llm = StructuredLLMClient(LLMConfig(openai_api_key="test-key"))
    fetch = Mock(side_effect=html_by_url.__getitem__)
    tool_outputs = {
        "worksheets/verify_price_v1_attempt_1.py": {"diff": 500},
        "worksheets/auditor_recheck_ws_price_diff_attempt_1.py": {"recomputed": 500},
    }

    def run_tool(_env: LocalIsolatedEnv, script: str, *, timeout_seconds: int) -> CompletedProcess[str]:
        assert timeout_seconds > 0
        return CompletedProcess([script], 0, stdout=json.dumps(tool_outputs[script]), stderr="")

    saver, conn = create_sqlite_checkpointer(env)
    try:
        with (
            patch.object(
                llm, "complete_json", autospec=True, return_value={
                    "our_product": skus[0],
                    "scenario": "feature_launch",
                    "core_decision": request,
                    "candidate_skus": skus,
                    "focus_metrics": ["同口径官方首发价差", "120Hz LTPO"],
                },
            ) as model,
            patch.object(LocalIsolatedEnv, "run_isolated_python", autospec=True, side_effect=run_tool) as tool,
        ):
            graph = build_specaudit_graph(checkpointer=saver, llm_client=llm, fetcher=fetch)
            config = {"configurable": {"thread_id": run_id}}
            planned = graph.invoke(
                {
                    "run_id": run_id,
                    "runs_root": str(tmp_path),
                    "env_backend": "local",
                    "source_targets": targets,
                    "raw_request": request,
                },
                config=config,
            )
            assert planned["__interrupt__"][0].value["type"] == "plan_approval"
            fetch.assert_not_called()

            draft = graph.invoke(Command(resume={"approved": True}), config=config)
            review = draft["__interrupt__"][0].value
            assert review["type"] == "human_review"
            assert review["claim_ids"]
            draft_report = json.loads(Path(draft["draft_report_path"]).read_text(encoding="utf-8"))
            assert {row["worksheet_id"]: row["result"] for row in draft_report["worksheets"]} == {
                "ws_price_diff": 500,
                "ws_ltpo_support": "2/2",
            }
            published = graph.invoke(
                Command(resume={
                    "report_content_sha256": review["report_content_sha256"],
                    "reviewer_name": "smoke",
                    "export_mode": "internal_review",
                    "decisions": {cid: {"status": "approved"} for cid in review["claim_ids"]},
                }),
                config=config,
            )

        assert not published.get("__interrupt__")
        assert published["publish_rejected_reason"] is None
        report = json.loads(Path(published["published_report_path"]).read_text(encoding="utf-8"))
        assert report["report_status"] == "complete"
        assert report["brief"]["our_product"] == skus[0]
        assert isinstance(report["published_claims"], list)
        price_claim = next(claim for claim in report["published_claims"] if claim["worksheet_id"] == "ws_price_diff")
        assert "500" in price_claim["claim_text"]
        assert Path(published["published_workbench_path"]).is_file()
        assert model.call_count >= 1
        assert all(entry.kwargs["tools"] is None for entry in model.call_args_list)
        assert fetch.call_args_list == [call(url) for url in html_by_url]
        assert [entry.args[1] for entry in tool.call_args_list] == list(tool_outputs)
    finally:
        conn.close()
