"""Assert the actual tool boundary, stop reason, and repair trajectory."""

import json
import subprocess
from unittest.mock import MagicMock, Mock, call

import httpx
import pytest
from pydantic import ValidationError

from core.llm import LLMConfig, LLMUnavailableError, StructuredLLMClient
from core.runner_subagent import SandboxRunnerSubagent, SubagentBudget

pytestmark = pytest.mark.guardrails


def _process(code: int, *, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["mock-python"], code, stdout=stdout, stderr=stderr)


@pytest.mark.parametrize("limit", [0, 1, 4, 12])
def test_repeated_model_requests_stop_at_exact_budget(runner_env: MagicMock, limit: int) -> None:
    budget = SubagentBudget(
        max_tool_calls_per_subagent=limit,
        max_consecutive_tool_errors=limit + 1,
        max_repeat_same_error=limit + 1,
    )
    generate = Mock(return_value="print('retry analysis')")
    # One extra result lets an off-by-one implementation fail on counts.
    runner_env.run_isolated_python.side_effect = [
        _process(1, stderr=f"ValueError: bad worksheet {attempt}") for attempt in range(limit + 1)
    ]

    result = SandboxRunnerSubagent(runner_env, budget).run_task("worksheet", generate)

    assert result.succeeded is False
    assert result.stop_reason == "max_tool_calls_per_subagent"
    assert result.attempts == limit
    assert result.exit_code == 1
    assert result.parsed_output is None
    assert result.final_script is None
    assert result.stdout == ""
    assert generate.call_count == limit
    assert [entry.args[0] for entry in generate.call_args_list] == list(range(1, limit + 1))
    assert runner_env.run_isolated_python.call_args_list == [
        call(f"worksheets/worksheet_attempt_{i}.py", timeout_seconds=budget.script_timeout_seconds)
        for i in range(1, limit + 1)
    ]
    log_path, log_text = runner_env.write_text.call_args.args
    assert log_path == result.log_rel_path
    log = json.loads(log_text)
    assert log["succeeded"] is False
    assert [item["attempt"] for item in log["error_traces"]] == list(range(1, limit + 1))


@pytest.mark.parametrize("timeout", [TimeoutError("private-details"), subprocess.TimeoutExpired("tool", 15, output=b"private-details")])
def test_timeout_fails_closed_after_one_call(runner_env: MagicMock, timeout: Exception) -> None:
    generate = Mock(return_value="print(123)")
    runner_env.run_isolated_python.side_effect = timeout

    result = SandboxRunnerSubagent(runner_env).run_task("timeout", generate)

    assert (result.succeeded, result.stop_reason, result.attempts, result.exit_code) == (
        False, "non_retryable_error", 1, 124
    )
    runner_env.run_isolated_python.assert_called_once()
    generate.assert_called_once()
    assert generate.call_args.args[0] == 1
    assert generate.call_args.args[2] == ""
    assert result.error_summary == "SUBPROCESS_TIMEOUT: exceeded 15s"
    assert "private-details" not in runner_env.write_text.call_args.args[1]


@pytest.mark.parametrize(
    ("failure", "feedback"),
    [
        (ConnectionError("private-details"), "ConnectionError: tool backend connection failed"),
        (_process(0, stdout='{"private-details":'), "JSONDecodeError: tool stdout was not valid JSON"),
        (_process(0, stdout="\ufffdprivate-details"), "JSONDecodeError: tool stdout was not valid JSON"),
        (_process(0, stdout='["private-details"]'), "InvalidOutput: tool stdout must be a JSON object"),
        (_process(0, stdout="null"), "InvalidOutput: tool stdout must be a JSON object"),
    ],
)
def test_tool_failure_survives_and_repairs(
    runner_env: MagicMock, failure: Exception | subprocess.CompletedProcess[str], feedback: str
) -> None:
    generate = Mock(side_effect=["print('first attempt')", "print('repair')"])
    runner_env.run_isolated_python.side_effect = [failure, _process(0, stdout='{"diff": 500}')]

    result = SandboxRunnerSubagent(runner_env).run_task("worksheet", generate)

    assert (result.succeeded, result.stop_reason, result.attempts) == (True, "completed", 2)
    assert result.parsed_output == {"diff": 500}
    assert [entry.args[0] for entry in runner_env.run_isolated_python.call_args_list] == [
        "worksheets/worksheet_attempt_1.py", "worksheets/worksheet_attempt_2.py"
    ]
    first_prompt, second_prompt = (entry.args[2] for entry in generate.call_args_list)
    assert not first_prompt
    assert "print('first attempt')" in second_prompt
    assert feedback in second_prompt
    assert "private-details" not in second_prompt
    assert "private-details" not in runner_env.write_text.call_args.args[1]


def test_repeated_invalid_output_hits_error_breaker(runner_env: MagicMock) -> None:
    generate = Mock(return_value="print('again')")
    runner_env.run_isolated_python.return_value = _process(0, stdout="[]")
    result = SandboxRunnerSubagent(runner_env, SubagentBudget(max_repeat_same_error=2)).run_task("repeat", generate)

    assert (result.stop_reason, result.attempts, result.parsed_output) == ("max_repeat_same_error", 2, None)
    assert runner_env.run_isolated_python.call_count == generate.call_count == 2


@pytest.mark.parametrize("limit", [-1, "bad"])
def test_invalid_budget_rejected(limit: int | str) -> None:
    with pytest.raises(ValidationError, match="max_tool_calls_per_subagent"):
        SubagentBudget.model_validate({"max_tool_calls_per_subagent": limit})


@pytest.mark.parametrize(
    ("provider", "response"),
    [
        ("openai", {"choices": [{"message": {"content": "{}", "tool_calls": [{"type": "function"}]}}]}),
        ("gemini", {"candidates": [{"content": {"parts": [{"text": "{}"}, {"functionCall": {"name": "calc"}}]}}]}),
    ],
)
def test_native_model_tool_requests_are_rejected(provider: str, response: dict) -> None:
    send = Mock(return_value=httpx.Response(200, json=response))
    client = StructuredLLMClient(
        LLMConfig(provider=provider, openai_api_key="test", gemini_api_key="test"),
        transport=httpx.MockTransport(send),
    )
    with pytest.raises(ValueError, match="Zero-Tool"):
        client.complete_json(system_prompt="system", user_prompt="compare", tools=[{"name": "calc"}])
    send.assert_not_called()

    with pytest.raises(LLMUnavailableError, match="model requested a tool"):
        client.complete_json(system_prompt="system", user_prompt="compare", tools=None)
    send.assert_called_once()
    wire_payload = json.loads(send.call_args.args[0].content)
    assert not {"tools", "tool_choice", "functions", "function_call", "toolConfig"} & wire_payload.keys()
