"""Isolated sandbox execution sub-agent with SWE-agent circuit breakers & paired Error Memory."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field

from core.env import LocalIsolatedEnv
from core.schemas import ErrorTrace


class SubagentBudget(BaseModel):
    """SWE-agent style execution & error caps (loaded from configs/budgets.yaml)."""

    max_consecutive_tool_errors: int = Field(default=3, ge=1)
    max_repeat_same_error: int = Field(default=2, ge=1)
    max_tool_calls_per_subagent: int = Field(default=12, ge=0)
    error_memory_keep_recent_pairs: int = Field(default=2, ge=0)
    error_head_lines: int = Field(default=15, ge=0)
    error_tail_lines: int = Field(default=50, ge=0)
    script_timeout_seconds: int = Field(default=15, ge=1)


class SubagentRunResult(BaseModel):
    """Clean structured output returned from the sandbox sub-agent to the main graph."""

    succeeded: bool
    stop_reason: str
    attempts: int
    final_script: Optional[str] = None
    exit_code: Optional[int] = None
    stdout: str = ""
    parsed_output: Optional[Dict[str, Any]] = None
    error_summary: Optional[str] = None
    log_rel_path: Optional[str] = None


_NON_RETRYABLE_PATTERNS = (
    "HTTP Error 403",
    "403 Forbidden",
    "SandboxSecurityError",
    "PermissionError",
    "SUBPROCESS_TIMEOUT",
)


def load_subagent_budget(config_path: Path | str = "configs/budgets.yaml") -> SubagentBudget:
    path = Path(config_path)
    if not path.exists():
        return SubagentBudget()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sub = data.get("subagent", {})
    return SubagentBudget.model_validate(sub)


def truncate_stderr(stderr: str, head_lines: int = 15, tail_lines: int = 50) -> str:
    """Keep the first ``head_lines`` and last ``tail_lines`` to preserve traceback tails."""
    lines = stderr.splitlines()
    if len(lines) <= head_lines + tail_lines:
        return stderr
    omitted = len(lines) - head_lines - tail_lines
    return "\n".join(
        lines[:head_lines]
        + [f"...[omitted {omitted} lines]..."]
        + (lines[-tail_lines:] if tail_lines else [])
    )


def compute_error_fingerprint(stderr: str, exit_code: int) -> str:
    """Fingerprint the error type and final traceback line to detect repeat loops."""
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    tail_line = lines[-1] if lines else f"exit_{exit_code}"
    # Strip memory addresses or transient temp paths so identical logical errors hash identically.
    normalized = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", tail_line)
    normalized = re.sub(r"attempt_\d+\.py", "attempt_N.py", normalized)
    return hashlib.sha256(f"{exit_code}:{normalized}".encode("utf-8")).hexdigest()[:16]


def is_non_retryable(stderr: str) -> bool:
    return any(pat in stderr for pat in _NON_RETRYABLE_PATTERNS)


def format_error_memory_for_llm(
    traces: List[ErrorTrace], keep_recent: int = 2
) -> str:
    """Render paired (failed_code + truncated_stderr) for recent attempts, folding older ones."""
    if not traces:
        return ""
    split_at = max(0, len(traces) - keep_recent)
    older, recent = traces[:split_at], traces[split_at:]

    sections: List[str] = []
    for t in older:
        last_line = t.truncated_stderr.splitlines()[-1] if t.truncated_stderr.strip() else "unknown error"
        sections.append(f"[Attempt #{t.attempt} folded]: exit={t.exit_code} | {last_line}")

    for t in recent:
        sections.append(
            f"=== Attempt #{t.attempt} FAILED (exit_code={t.exit_code}, fp={t.error_fingerprint}) ===\n"
            f"[Failed Code]:\n```python\n{t.failed_code_or_args}\n```\n"
            f"[Real Stderr]:\n{t.truncated_stderr}\n"
        )
    return "\n".join(sections)


class SandboxRunnerSubagent:
    """Executes Python scripts inside an isolated per-run workspace with SWE-agent guards.

    All debugging noise and ErrorTrace history stay local to this sub-agent and are persisted
    to ``db/runner_logs/``; the main LangGraph state receives only ``SubagentRunResult``.
    """

    def __init__(
        self,
        env: LocalIsolatedEnv,
        budget: Optional[SubagentBudget] = None,
    ) -> None:
        self.env = env
        self.budget = budget or load_subagent_budget()

    def execute_python_once(self, script_name: str, code: str) -> subprocess.CompletedProcess[str]:
        """Run a single Python script via the active EnvironmentBackend isolation boundary."""
        script_rel = f"worksheets/{script_name}"
        self.env.write_text(script_rel, code)
        try:
            return self.env.run_isolated_python(
                script_rel, timeout_seconds=self.budget.script_timeout_seconds
            )
        except (subprocess.TimeoutExpired, TimeoutError):
            return subprocess.CompletedProcess(
                args=[self.env.backend_kind, script_rel],
                returncode=124,
                stdout="",
                stderr=f"SUBPROCESS_TIMEOUT: exceeded {self.budget.script_timeout_seconds}s",
            )
        except ConnectionError:
            return subprocess.CompletedProcess(
                args=[self.env.backend_kind, script_rel],
                returncode=1,
                stdout="",
                stderr="ConnectionError: tool backend connection failed",
            )

    def run_task(
        self,
        task_id: str,
        code_generator: Callable[[int, List[ErrorTrace], str], str],
        expect_json_stdout: bool = True,
    ) -> SubagentRunResult:
        """Iteratively generate and run Python scripts until success or a circuit breaker fires."""
        traces: List[ErrorTrace] = []
        consecutive_errors = 0
        fp_counts: Dict[str, int] = {}

        for attempt in range(1, self.budget.max_tool_calls_per_subagent + 1):
            memory_prompt = format_error_memory_for_llm(
                traces, keep_recent=self.budget.error_memory_keep_recent_pairs
            )
            code = code_generator(attempt, traces, memory_prompt)
            proc = self.execute_python_once(f"{task_id}_attempt_{attempt}.py", code)

            if proc.returncode == 0:
                parsed: Optional[Dict[str, Any]] = None
                stderr = ""
                if expect_json_stdout:
                    try:
                        output = json.loads(proc.stdout.strip())
                    except (ValueError, RecursionError):
                        stderr = "JSONDecodeError: tool stdout was not valid JSON"
                    else:
                        if isinstance(output, dict):
                            parsed = output
                        else:
                            stderr = "InvalidOutput: tool stdout must be a JSON object"
                if not stderr:
                    log_path = self._save_logs(task_id, traces, final_code=code, succeeded=True)
                    return SubagentRunResult(
                        succeeded=True,
                        stop_reason="completed",
                        attempts=attempt,
                        final_script=code,
                        exit_code=0,
                        stdout=proc.stdout.strip(),
                        parsed_output=parsed,
                        log_rel_path=log_path,
                    )
                proc = subprocess.CompletedProcess(proc.args, returncode=1, stdout="", stderr=stderr)

            # Failure path: record paired ErrorTrace and evaluate circuit breakers.
            consecutive_errors += 1
            trunc = truncate_stderr(
                proc.stderr or proc.stdout or "Unknown execution failure",
                head_lines=self.budget.error_head_lines,
                tail_lines=self.budget.error_tail_lines,
            )
            fp = compute_error_fingerprint(trunc, proc.returncode)
            fp_counts[fp] = fp_counts.get(fp, 0) + 1

            traces.append(
                ErrorTrace(
                    attempt=attempt,
                    failed_code_or_args=code,
                    exit_code=proc.returncode,
                    truncated_stderr=trunc,
                    error_fingerprint=fp,
                )
            )

            if is_non_retryable(trunc):
                return self._abort(task_id, "non_retryable_error", attempt, proc.returncode, traces)
            if fp_counts[fp] >= self.budget.max_repeat_same_error:
                return self._abort(task_id, "max_repeat_same_error", attempt, proc.returncode, traces)
            if consecutive_errors >= self.budget.max_consecutive_tool_errors:
                return self._abort(
                    task_id, "max_consecutive_tool_errors", attempt, proc.returncode, traces
                )

        return self._abort(
            task_id,
            "max_tool_calls_per_subagent",
            self.budget.max_tool_calls_per_subagent,
            traces[-1].exit_code if traces else 1,
            traces,
        )

    def _save_logs(
        self, task_id: str, traces: List[ErrorTrace], final_code: Optional[str], succeeded: bool
    ) -> str:
        rel = f"db/runner_logs/{task_id}.json"
        payload = {
            "task_id": task_id,
            "succeeded": succeeded,
            "attempts": len(traces) + (1 if succeeded else 0),
            "error_traces": [t.model_dump() for t in traces],
            "final_code": final_code,
        }
        self.env.write_text(rel, json.dumps(payload, ensure_ascii=False, indent=2))
        return rel

    def _abort(
        self,
        task_id: str,
        reason: str,
        attempts: int,
        exit_code: Optional[int],
        traces: List[ErrorTrace],
    ) -> SubagentRunResult:
        log_path = self._save_logs(task_id, traces, final_code=None, succeeded=False)
        last_err = traces[-1].truncated_stderr if traces else reason
        return SubagentRunResult(
            succeeded=False,
            stop_reason=reason,
            attempts=attempts,
            exit_code=exit_code,
            error_summary=last_err,
            log_rel_path=log_path,
        )
