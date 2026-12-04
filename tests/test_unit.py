"""Unit contracts for intent, prompts, parsing, cleaning, calculations and edge adapters."""

import json
import subprocess
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
from pydantic import ValidationError

from core.auditor_subagent import _independent_recompute_check
from core.calculator import (
    ComparableConditionError,
    compute_sku_price_diff,
    compute_voc_mention_rate,
    compute_within_sample_support,
    normalize_storage_gb,
)
from core.collector import (
    collect_and_parse_isolated,
    collect_target,
    sanitize_html_and_extract_text,
)
from core.db import RunDatabase
from core.env import LocalIsolatedEnv, is_docker_daemon_available
from core.extractor import extract_specs_zero_tool, match_expectation_gap_review
from core.intent import apply_clarification_answers, recognize_and_rewrite_intent
from core.llm import (
    LLMConfig,
    LLMUnavailableError,
    StructuredLLMClient,
    extract_json_object,
)
from core.prompts import PromptRegistry, render_template
from core.rag import tokenize_bilingual
from core.runner_subagent import (
    SandboxRunnerSubagent,
    SubagentBudget,
    load_subagent_budget,
    truncate_stderr,
)
from core.search import (
    AuthoritativeSourceRegistry,
    AuthoritativeSourceSearcher,
    extract_domain,
)
from core.verifier import parse_amounts

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("text", ['{"price": 3999}', '```json\n{"price": 3999}\n```', '结果：{"price": 3999}'])
def test_json_object_formats(text: str) -> None:
    assert extract_json_object(text) == {"price": 3999}


@pytest.mark.parametrize("text", [None, "", " \t", "[]", '[{"price": 3999}]', "null", '{"price":', '说明 {private-output}'])
def test_json_object_rejects_wrong_shape_without_echo(text: str | None) -> None:
    with pytest.raises(ValueError) as err:
        extract_json_object(text)
    assert "private-output" not in str(err.value)


def test_json_empty_object_and_long_content() -> None:
    payload = {"details": "参数说明" * 10_000}
    assert extract_json_object("{}") == {}
    assert extract_json_object(json.dumps(payload)) == payload


@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize(
    "failure",
    [httpx.ReadTimeout("private-upstream-detail"), httpx.Response(502), httpx.Response(200, json={})],
)
def test_llm_http_failure_has_stable_domain_exception(provider: str, failure: Exception | httpx.Response) -> None:
    send = Mock(side_effect=[failure])
    client = StructuredLLMClient(
        LLMConfig(provider=provider, openai_api_key="mock-key", gemini_api_key="mock-key"),
        transport=httpx.MockTransport(send),
    )
    with pytest.raises(LLMUnavailableError, match="completion failed") as err:
        client.complete_json(system_prompt="system", user_prompt="request")
    assert "private-upstream-detail" not in str(err.value)
    send.assert_called_once()


def test_llm_without_api_key_fails_before_transport() -> None:
    send = Mock()
    client = StructuredLLMClient(LLMConfig(), transport=httpx.MockTransport(send))
    with pytest.raises(LLMUnavailableError, match="No LLM API key"):
        client.complete_json(system_prompt="s", user_prompt="u")
    send.assert_not_called()


def test_prompt_render_preserves_braces_and_empty_values() -> None:
    variables = {"raw": '{"a": "{{missing}}"}', "none": None, "items": [], "map": {}, "count": 10**40}
    assert render_template("{{ raw }}|{{none}}|{{items}}|{{map}}|{{count}}|{{missing}}", variables) == (
        '{"a": "{{missing}}"}||[]|{}|' + str(10**40) + "|{{missing}}"
    )
    registry = PromptRegistry()
    assert "intent_rewrite" in registry.list_names()
    with pytest.raises(KeyError, match="missing_template"):
        registry.get("missing_template")


@pytest.mark.parametrize("request_text", ["", "  ", "Xiaomi 15 最近表现不佳"])
def test_intent_asks_for_missing_decision_and_merges_answers(request_text: str) -> None:
    llm = StructuredLLMClient(LLMConfig())
    base = recognize_and_rewrite_intent(request_text, llm_client=llm, existing_brief={})
    assert base.provider_used == "heuristic_fallback"
    assert base.needs_clarification
    assert "core_decision" in {question.field for question in base.clarification_questions}
    resolved = apply_clarification_answers(base, {
        "our_product": "Xiaomi 15",
        "scenario": "post_launch_review（上市后复盘）",
        "core_decision": "对比游戏帧率下降",
        "candidate_skus": "Xiaomi 15、OPPO Find X8",
    })
    assert resolved.scenario == "post_launch_review"
    assert resolved.candidate_skus == ["Xiaomi 15", "OPPO Find X8"]
    assert "对比游戏帧率下降" in resolved.rewritten_prompt
    assert base.core_decision is None


@pytest.mark.parametrize("payload", [{"scenario": "unknown"}, {"candidate_skus": 123}])
def test_intent_falls_back_on_bad_model_types(payload: dict) -> None:
    model = StructuredLLMClient(LLMConfig(openai_api_key="test"))
    text = "对比 Xiaomi 15 和 OPPO Find X8 的首发价格"
    with patch.object(model, "complete_json", autospec=True, return_value=payload) as complete:
        result = recognize_and_rewrite_intent(text, llm_client=model)
    assert result.provider_used == "heuristic_fallback"
    assert result.candidate_skus == ["Xiaomi 15", "OPPO Find X8"]
    assert result.scenario == "feature_launch"
    assert not result.needs_clarification
    assert complete.call_args.kwargs["tools"] is None


def test_html_sanitizer_normalizes_and_discards_noncontent() -> None:
    raw = '<p title="spec" onclick="void(0)">  价格&nbsp; 3999 元   &amp; 120Hz </p><style>content</style>'
    cleaned, text = sanitize_html_and_extract_text(raw)
    assert cleaned == '<p title="spec">  价格\xa0 3999 元   &amp; 120Hz </p>'
    assert text == "价格 3999 元 & 120Hz"
    assert sanitize_html_and_extract_text("") == ("", "")
    assert sanitize_html_and_extract_text("<script>ignored</script>") == ("", "")


@pytest.mark.parametrize("failure", [TimeoutError("private"), ConnectionError("private")])
def test_collection_records_capture_failure(tmp_path: Path, failure: Exception) -> None:
    env = LocalIsolatedEnv("unit-collection", runs_root=tmp_path)
    fetch = Mock(side_effect=failure)
    target = {
        "evidence_id": "src_mock",
        "source_type": "official_spec",
        "sku_name": "PhoneA",
        "sensitivity": "public",
        "original_url": "https://example.invalid/spec",
    }
    db = RunDatabase(env)
    record, created = collect_target(env, db, target, fetcher=fetch)
    assert created
    assert record.capture_status == "failed"
    assert "private" not in env.read_text(record.plain_text_path)
    assert db.get_evidence("src_mock") == record
    fetch.assert_called_once_with(target["original_url"])


def test_isolated_collection_rejects_incomplete_batch_before_db_writes(runner_env: MagicMock) -> None:
    runner_env.run_isolated_python.return_value = subprocess.CompletedProcess([], 0, "", "")
    runner_env.read_text.return_value = '{"items": []}'
    db = Mock(spec=RunDatabase)
    with pytest.raises(ValueError, match="different number of items"):
        collect_and_parse_isolated(runner_env, db, [{"evidence_id": "src_001", "raw_html": "<p>spec</p>"}])
    db.save_evidence.assert_not_called()


@pytest.mark.parametrize(
    ("payload", "field"),
    [({}, "evidence_id"), ({"evidence_id": "src", "sku_name": "PhoneA", "ram_gb": "invalid"}, "ram_gb")],
)
def test_structured_extraction_rejects_invalid_payload(payload: dict, field: str) -> None:
    model = Mock(return_value=payload)
    with pytest.raises(ValidationError, match=field):
        extract_specs_zero_tool("src", "PhoneA", "120Hz", model)
    assert model.call_args.args[1] is None


def test_deterministic_extraction_and_voc_match() -> None:
    text = "PhoneA 16+512GB 首发价 3999 元\n5000mAh 100W快充 120Hz LTPO"
    spec = extract_specs_zero_tool("src", "PhoneA", text)
    assert (spec.ram_gb, spec.storage_gb, spec.price_cny, spec.supports_ltpo) == (16, 512, 3999, True)
    assert spec.missing_fields == []
    assert len(extract_specs_zero_tool("src", "PhoneA", "").missing_fields) == 7
    assert match_expectation_gap_review("游戏体验\n物流慢\n 120Hz 重负载时掉帧 ") == "120Hz 重负载时掉帧"
    assert match_expectation_gap_review("游戏体验\n机器发热") is None
    assert match_expectation_gap_review("游戏掉帧", scenario_keywords=[]) is None
    assert tokenize_bilingual("120Hz 游戏") == ["120hz", "游", "戏", "游戏"]
    assert tokenize_bilingual("") == []


@pytest.fixture
def price_inputs() -> tuple[dict, dict]:
    conditions = {"region": "CN", "channel": "official", "price_type": "launch", "date": "2026-11-01"}
    a = {"sku_name": "PhoneA", "price_cny": 3999, "ram_gb": 12, "storage_gb": 256, "evidence_id": "src_a"}
    b = {"sku_name": "PhoneB", "price_cny": 4499.25, "ram_gb": 16, "storage_gb": 512, "evidence_id": "src_b"}
    return dict(a, comparable_conditions=conditions), dict(b, comparable_conditions=conditions.copy())


def test_price_diff_preserves_fraction_and_scope(price_inputs: tuple[dict, dict]) -> None:
    a, b = price_inputs
    worksheet = compute_sku_price_diff("price", a, b)
    assert worksheet.result == 500.25
    assert worksheet.unit == "CNY"
    assert worksheet.attribution_note and "多变量同时变化" in worksheet.attribution_note
    assert parse_amounts("差额 −1,500.25 元") == [(Decimal("-1500.25"), "元")]


def test_price_ratio_boundaries(price_inputs: tuple[dict, dict]) -> None:
    a, b = price_inputs
    b["comparable_conditions"]["channel"] = ""
    with pytest.raises(ComparableConditionError, match="channel"):
        compute_sku_price_diff("price", a, b)
    assert compute_within_sample_support("sample", "LTPO", [], {}).result == "0/0"
    assert compute_within_sample_support("sample", "LTPO", [{"sku_name": "A", "value": None}], {}).denominator == 0
    enormous = 10**100
    assert compute_voc_mention_rate("voc", "heat", enormous, 2 * enormous, "demo", "one week", "hash", []).result == 50
    with pytest.raises(ValueError, match="denominator"):
        compute_voc_mention_rate("voc", "heat", 3, 2, "demo", "one week", "hash", [])
    with pytest.raises(ValueError, match="must be > 0"):
        compute_voc_mention_rate("voc", "heat", 0, 0, "demo", "one week", "hash", [])
    assert normalize_storage_gb(1, " tb ") == 1024
    with pytest.raises(ValueError, match="Unsupported storage unit"):
        normalize_storage_gb(1, "")


@pytest.mark.parametrize("output", ['{}', '{"recomputed": null}', '{"recomputed": "bad"}', '{"recomputed": true}'])
def test_auditor_reports_invalid_recompute_instead_of_raising(
    runner_env: MagicMock, price_inputs: tuple[dict, dict], output: str
) -> None:
    runner_env.run_isolated_python.return_value = subprocess.CompletedProcess([], 0, output, "")
    worksheet = compute_sku_price_diff("price", *price_inputs)
    note = _independent_recompute_check(worksheet, runner_env)
    assert note and "缺少数值型 recomputed" in note
    runner_env.run_isolated_python.assert_called_once()


def test_error_budget_config_and_zero_tail(tmp_path: Path, runner_env: MagicMock) -> None:
    settings = tmp_path / "budgets.yaml"
    assert load_subagent_budget(settings) == SubagentBudget()
    settings.write_text("subagent:\n  max_tool_calls_per_subagent: 2\n", encoding="utf-8")
    assert load_subagent_budget(settings).max_tool_calls_per_subagent == 2
    assert truncate_stderr("start\nmid\nend", head_lines=1, tail_lines=0) == "start\n...[omitted 2 lines]..."
    runner_env.run_isolated_python.return_value = subprocess.CompletedProcess([], 0, "text", "")
    output = SandboxRunnerSubagent(runner_env).run_task("plain", Mock(return_value="print('text')"), expect_json_stdout=False)
    assert output.succeeded and output.stdout == "text" and output.parsed_output is None


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("https://Example.COM:443/spec", "example.com"),
        ("https://[::1]/spec", "::1"),
        ("https://[malformed", ""),
        ("https://user:password@example.com/spec", ""),
        ("", ""),
        ("mailto:info@example.com", ""),
    ],
)
def test_extract_domain_validates_authority(url: str, host: str) -> None:
    assert extract_domain(url) == host


@pytest.mark.parametrize("error", [httpx.ReadTimeout("mock timeout"), httpx.Response(200, json={"organic": [None]})])
def test_search_backfills_when_tool_unavailable_or_malformed(error: Exception | httpx.Response) -> None:
    send = Mock(side_effect=[error] * 12)
    registry = AuthoritativeSourceRegistry()
    searcher = AuthoritativeSourceSearcher(
        registry, search_provider="serper", serper_api_key="test", transport=httpx.MockTransport(send)
    )
    hits = searcher.search(["Xiaomi 15"])
    assert send.called
    assert hits and all(hit.sku_name == "Xiaomi 15" and registry.classify_domain(hit.url) for hit in hits)
    assert searcher.search([]) == []


def test_search_normalizes_planned_serper_hits_and_removes_duplicates() -> None:
    model = StructuredLLMClient(LLMConfig(openai_api_key="test"))
    query = {"sku_name": "Xiaomi 15", "source_type": "price", "query": "Xiaomi 15 首发价"}
    expected_url = "https://item.jd.com/example"
    listing = {"link": expected_url, "title": "<价格>", "snippet": "3999 元 & 官方"}
    send = Mock(return_value=httpx.Response(200, json={"organic": [
        listing,
        listing,
        {"link": "https://example.invalid/spec", "title": "非白名单"},
    ]}))
    searcher = AuthoritativeSourceSearcher(
        llm_client=model, search_provider="serper", serper_api_key="test", transport=httpx.MockTransport(send)
    )
    with patch.object(model, "complete_json", autospec=True, return_value={"queries": [query, None]}) as complete:
        hits = searcher.search(["Xiaomi 15"])

    assert [hit.url for hit in hits] == [expected_url]
    assert complete.call_args.kwargs["tools"] is None
    send.assert_called_once()
    assert json.loads(send.call_args.args[0].content)["q"] == query["query"]
    target, = searcher.to_source_targets(hits)
    assert (target["evidence_id"], target["channel"], target["price_type"]) == ("src_001", "official_store", "launch")
    assert "&lt;价格&gt;" in target["raw_html"]
    assert "3999 元 &amp; 官方" in target["raw_html"]


@pytest.mark.parametrize("result", [subprocess.CompletedProcess([], 0, "", ""), TimeoutError()])
def test_docker_availability_uses_mock_process(result: subprocess.CompletedProcess | Exception) -> None:
    with (
        patch("core.env.shutil.which", return_value="/test/docker"),
        patch("core.env.subprocess.run", side_effect=[result]) as invoke,
    ):
        assert is_docker_daemon_available() is isinstance(result, subprocess.CompletedProcess)
    invoke.assert_called_once()
    assert invoke.call_args.args[0] == ["docker", "info"]
