"""Replay committed Runner responses and assert contract fields and ordered calls."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, Mock, call

import pytest

from core.runner_subagent import SandboxRunnerSubagent, SubagentBudget

pytestmark = pytest.mark.regression

golden = json.loads(Path(__file__).with_name("golden_cases.json").read_text(encoding="utf-8"))
assert golden["schema_version"] == 1
assert golden["cases"]
assert len({case["id"] for case in golden["cases"]}) == len(golden["cases"])


@pytest.mark.parametrize("case", golden["cases"], ids=lambda case: case["id"])
def test_golden_runner_trajectory(runner_env: MagicMock, case: dict) -> None:
    budget = SubagentBudget.model_validate(case["budget"])
    steps = case["steps"]
    expected = case["expected"]
    scripts = [step["script"] for step in steps]
    model = Mock(side_effect=scripts)
    runner_env.run_isolated_python.side_effect = [
        subprocess.CompletedProcess(
            ["mock-python"], step["returncode"], stdout=step.get("stdout", ""), stderr=step.get("stderr", "")
        )
        for step in steps
    ]

    result = SandboxRunnerSubagent(runner_env, budget).run_task(case["task_id"], model)

    fields = {"succeeded", "stop_reason", "attempts", "exit_code", "parsed_output"}
    assert result.model_dump(include=fields) == {field: expected[field] for field in fields}
    assert result.final_script == (scripts[-1] if expected["succeeded"] else None)
    assert model.call_count == len(steps) == expected["attempts"]
    assert [entry.args[0] for entry in model.call_args_list] == list(range(1, len(steps) + 1))
    for entry, marker in zip(model.call_args_list, expected["feedback"], strict=True):
        if marker is None:
            assert entry.args[2] == ""
        else:
            assert marker in entry.args[2]

    assert runner_env.run_isolated_python.call_args_list == [
        call(path, timeout_seconds=budget.script_timeout_seconds) for path in expected["tool_scripts"]
    ]
    writes = runner_env.write_text.call_args_list
    assert writes[:-1] == [
        call(path, script) for path, script in zip(expected["tool_scripts"], scripts, strict=True)
    ]
    log_path, log_text = writes[-1].args
    assert log_path == result.log_rel_path == f"db/runner_logs/{case['task_id']}.json"
    log = json.loads(log_text)
    assert log["attempts"] == expected["attempts"]
    assert log["succeeded"] == expected["succeeded"]
    assert [trace["truncated_stderr"] for trace in log["error_traces"]] == expected["log_errors"]
