"""Online workbench protocol adapter aligned with LangGraph interrupt/resume state streams."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from langgraph.types import Command
from pydantic import BaseModel, Field

from core.env import LocalIsolatedEnv, create_env_backend
from core.graph import SpecAuditState, build_specaudit_graph, create_sqlite_checkpointer
from core.llm import StructuredLLMClient
from core.schemas import AuditTrailExport
from core.search import AuthoritativeSourceSearcher


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert LangGraph Interrupt/BaseModel objects into JSON-serializable structures."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, BaseModel):
        return _to_json_safe(obj.model_dump())
    if hasattr(obj, "value") and not isinstance(obj, dict):
        return {
            "value": _to_json_safe(obj.value),
            "id": str(getattr(obj, "id", "") or ""),
            "resumable": bool(getattr(obj, "resumable", True)),
        }
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item) for item in obj]
    return str(obj)


class ProtocolEvent(BaseModel):
    """Normalized online protocol event for LangGraph Studio / Open Agent Platform integration."""

    event: Literal["values", "interrupt", "end"]
    thread_id: str
    data: Dict[str, Any] = Field(default_factory=dict)


class ProtocolThreadSnapshot(BaseModel):
    """Serializable view of a thread's active interrupts, version bindings, and exported artifacts."""

    thread_id: str
    run_id: str
    status: Literal["interrupted", "completed", "rejected"]
    interrupt_type: Optional[str] = None
    interrupt_payload: Optional[Dict[str, Any]] = None
    plan_version: int = 1
    report_version: int = 0
    report_content_sha256: Optional[str] = None
    publish_rejected_reason: Optional[str] = None
    artifacts: Dict[str, str] = Field(default_factory=dict)
    state_keys: List[str] = Field(default_factory=list)


class LangGraphProtocolAdapter:
    """Bridges SpecAudit's LangGraph state machine to online thread/interrupt/resume clients."""

    def __init__(
        self,
        *,
        runs_root: str | Path = "data/runs",
        env_backend: str = "local",
        llm_client: Optional[StructuredLLMClient] = None,
        searcher: Optional[AuthoritativeSourceSearcher] = None,
        fetcher: Optional[Callable[[str], str]] = None,
        auditor_llm_callable: Optional[Callable[[str, Optional[List[Any]]], Dict[str, Any]]] = None,
        use_sandbox_script_check: bool = True,
    ) -> None:
        self.runs_root = str(runs_root)
        self.env_backend = env_backend
        self.llm_client = llm_client or StructuredLLMClient()
        self.searcher = searcher or AuthoritativeSourceSearcher(llm_client=self.llm_client)
        self.fetcher = fetcher
        self.auditor_llm_callable = auditor_llm_callable
        self.use_sandbox_script_check = use_sandbox_script_check
        self._lock = threading.Lock()
        self._threads: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _extract_interrupt(out: Dict[str, Any], state_snap: Any = None) -> Optional[Dict[str, Any]]:
        raw_intrs = out.get("__interrupt__")
        if isinstance(raw_intrs, (list, tuple)) and raw_intrs:
            first = raw_intrs[0]
            val = first.value if hasattr(first, "value") else first
            return dict(val) if isinstance(val, dict) else {"value": val}
        tasks = getattr(state_snap, "tasks", None) or ()
        for t in tasks:
            t_intrs = getattr(t, "interrupts", None) or ()
            if t_intrs:
                val = t_intrs[0].value if hasattr(t_intrs[0], "value") else t_intrs[0]
                return dict(val) if isinstance(val, dict) else {"value": val}
        return None

    @classmethod
    def _build_snapshot(
        cls,
        thread_id: str,
        run_id: str,
        values: Dict[str, Any],
        *,
        state_snap: Any = None,
    ) -> ProtocolThreadSnapshot:
        intr_payload = cls._extract_interrupt(values, state_snap=state_snap)
        rejected_reason = values.get("publish_rejected_reason")
        if intr_payload is not None:
            status: Literal["interrupted", "completed", "rejected"] = "interrupted"
        elif rejected_reason:
            status = "rejected"
        else:
            status = "completed"

        artifacts: Dict[str, str] = {}
        for key in (
            "draft_report_path",
            "draft_workbench_path",
            "published_report_path",
            "published_workbench_path",
            "audit_trail_path",
        ):
            val = values.get(key)
            if val:
                artifacts[key] = str(val)

        return ProtocolThreadSnapshot(
            thread_id=thread_id,
            run_id=run_id,
            status=status,
            interrupt_type=str(intr_payload["type"]) if intr_payload and "type" in intr_payload else None,
            interrupt_payload=intr_payload,
            plan_version=int(values.get("plan_version") or 1),
            report_version=int(values.get("report_version") or 0),
            report_content_sha256=(
                str(values["report_content_sha256"]) if values.get("report_content_sha256") else None
            ),
            publish_rejected_reason=str(rejected_reason) if rejected_reason else None,
            artifacts=artifacts,
            state_keys=sorted(str(k) for k in values.keys()),
        )

    def create_thread(
        self,
        raw_request: str = "",
        *,
        thread_id: Optional[str] = None,
        brief: Optional[Dict[str, Any]] = None,
        source_targets: Optional[List[Dict[str, Any]]] = None,
        comparable_conditions: Optional[Dict[str, str]] = None,
    ) -> ProtocolThreadSnapshot:
        """Start a new isolated graph thread and execute until the first HITL interrupt or completion."""
        tid = thread_id or f"thread_{uuid.uuid4().hex[:8]}"
        env: LocalIsolatedEnv = create_env_backend(tid, runs_root=self.runs_root, env_backend=self.env_backend)
        saver, conn = create_sqlite_checkpointer(env)
        graph = build_specaudit_graph(
            checkpointer=saver,
            fetcher=self.fetcher,
            llm_client=self.llm_client,
            searcher=self.searcher,
            auditor_llm_callable=self.auditor_llm_callable,
            use_sandbox_script_check=self.use_sandbox_script_check,
        )
        config: Dict[str, Any] = {"configurable": {"thread_id": tid}}
        initial: SpecAuditState = {
            "run_id": tid,
            "runs_root": self.runs_root,
            "env_backend": self.env_backend,
            "raw_request": raw_request,
        }
        if brief is not None:
            initial["brief"] = dict(brief)
        if source_targets is not None:
            initial["source_targets"] = list(source_targets)
        if comparable_conditions is not None:
            initial["comparable_conditions"] = dict(comparable_conditions)

        out = dict(graph.invoke(initial, config=config))
        with self._lock:
            self._threads[tid] = {
                "run_id": tid,
                "graph": graph,
                "config": config,
                "env": env,
                "conn": conn,
                "last_out": out,
            }
        snap = graph.get_state(config)
        return self._build_snapshot(tid, tid, out, state_snap=snap)

    def _get_session(self, thread_id: str) -> Dict[str, Any]:
        with self._lock:
            sess = self._threads.get(thread_id)
        if sess is None:
            raise KeyError(f"Unknown protocol thread_id: {thread_id}")
        return sess

    def get_thread_state(self, thread_id: str) -> ProtocolThreadSnapshot:
        """Read current thread snapshot directly from LangGraph's checkpointer state."""
        sess = self._get_session(thread_id)
        snap = sess["graph"].get_state(sess["config"])
        merged: Dict[str, Any] = {}
        snap_vals = getattr(snap, "values", None)
        if isinstance(snap_vals, dict):
            merged.update(snap_vals)
        if isinstance(sess.get("last_out"), dict):
            merged.update(sess["last_out"])
        return self._build_snapshot(thread_id, sess["run_id"], merged, state_snap=snap)

    def resume_thread(self, thread_id: str, resume_payload: Any) -> ProtocolThreadSnapshot:
        """Resume an interrupted thread via LangGraph ``Command(resume=...)``."""
        sess = self._get_session(thread_id)
        out = dict(sess["graph"].invoke(Command(resume=resume_payload), config=sess["config"]))
        sess["last_out"] = out
        snap = sess["graph"].get_state(sess["config"])
        return self._build_snapshot(thread_id, sess["run_id"], out, state_snap=snap)

    def stream_thread(
        self,
        thread_id: str,
        resume_payload: Any,
    ) -> List[ProtocolEvent]:
        """Execute a resume step with ``stream_mode='values'`` and return normalized protocol events."""
        sess = self._get_session(thread_id)
        events: List[ProtocolEvent] = []
        last_values: Dict[str, Any] = {}
        for chunk in sess["graph"].stream(
            Command(resume=resume_payload),
            config=sess["config"],
            stream_mode="values",
        ):
            if isinstance(chunk, dict):
                last_values = dict(chunk)
                events.append(
                    ProtocolEvent(
                        event="values",
                        thread_id=thread_id,
                        data={
                            "plan_version": last_values.get("plan_version"),
                            "report_version": last_values.get("report_version"),
                            "report_status": last_values.get("report_status"),
                        },
                    )
                )
        snap = sess["graph"].get_state(sess["config"])
        snap_vals = getattr(snap, "values", None)
        if isinstance(snap_vals, dict):
            merged = dict(snap_vals)
            merged.update(last_values)
            last_values = merged
        sess["last_out"] = last_values
        snapshot = self._build_snapshot(thread_id, sess["run_id"], last_values, state_snap=snap)
        if snapshot.interrupt_payload is not None:
            events.append(
                ProtocolEvent(
                    event="interrupt",
                    thread_id=thread_id,
                    data=snapshot.interrupt_payload,
                )
            )
        events.append(
            ProtocolEvent(
                event="end",
                thread_id=thread_id,
                data={"status": snapshot.status, "artifacts": snapshot.artifacts},
            )
        )
        return events

    def submit_audit_trail(
        self,
        thread_id: str,
        audit_trail_payload: Dict[str, Any],
    ) -> ProtocolThreadSnapshot:
        """Convert a full ``AuditTrailExport`` JSON payload into ``human_review`` resume input."""
        trail = AuditTrailExport.model_validate(audit_trail_payload)
        decisions = {
            str(item["claim_id"]): {
                "status": str(item.get("human_review") or "pending"),
                "comment": str(item.get("reviewer_comment") or ""),
            }
            for item in trail.claim_decisions
            if isinstance(item, dict) and item.get("claim_id")
        }
        return self.resume_thread(
            thread_id,
            {
                "report_content_sha256": trail.report_content_sha256,
                "reviewer_name": trail.reviewer_name or "protocol_reviewer",
                "export_mode": trail.export_mode,
                "decisions": decisions,
            },
        )

    # --- Standard LangGraph Agent Protocol methods (compatible with langgraph_sdk) ---

    def _compile_thread_entry(self, tid: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        env: LocalIsolatedEnv = create_env_backend(tid, runs_root=self.runs_root, env_backend=self.env_backend)
        saver, conn = create_sqlite_checkpointer(env)
        graph = build_specaudit_graph(
            checkpointer=saver,
            fetcher=self.fetcher,
            llm_client=self.llm_client,
            searcher=self.searcher,
            auditor_llm_callable=self.auditor_llm_callable,
            use_sandbox_script_check=self.use_sandbox_script_check,
        )
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "run_id": tid,
            "graph": graph,
            "config": {"configurable": {"thread_id": tid}},
            "env": env,
            "conn": conn,
            "metadata": dict(metadata or {}),
            "created_at": now,
            "updated_at": now,
            "last_out": {},
        }

    def create_empty_thread(
        self,
        *,
        thread_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        if_exists: str = "raise",
    ) -> Dict[str, Any]:
        """Implement standard LangGraph ``POST /threads`` lifecycle."""
        tid = thread_id or str(uuid.uuid4())
        with self._lock:
            existing = self._threads.get(tid)
        if existing is not None:
            if if_exists == "do_nothing":
                return self.get_langgraph_thread(tid)
            raise FileExistsError(f"Thread already exists: {tid}")
        entry = self._compile_thread_entry(tid, metadata=metadata)
        with self._lock:
            self._threads[tid] = entry
        return self.get_langgraph_thread(tid)

    def _build_invocation_payload(
        self,
        tid: str,
        *,
        input_data: Optional[Dict[str, Any]] = None,
        command: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if isinstance(command, dict) and "resume" in command:
            return Command(resume=command["resume"])
        if isinstance(input_data, dict):
            payload: Dict[str, Any] = dict(input_data)
            payload.setdefault("run_id", tid)
            payload.setdefault("runs_root", self.runs_root)
            payload.setdefault("env_backend", self.env_backend)
            return payload
        return {
            "run_id": tid,
            "runs_root": self.runs_root,
            "env_backend": self.env_backend,
        }

    def run_thread_wait(
        self,
        thread_id: str,
        *,
        input_data: Optional[Dict[str, Any]] = None,
        command: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Implement standard LangGraph ``POST /threads/{thread_id}/runs/wait``."""
        sess = self._get_session(thread_id)
        payload = self._build_invocation_payload(thread_id, input_data=input_data, command=command)
        out = dict(sess["graph"].invoke(payload, config=sess["config"]))
        sess["last_out"] = out
        sess["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return dict(_to_json_safe(out))

    def stream_thread_sse(
        self,
        thread_id: str,
        *,
        input_data: Optional[Dict[str, Any]] = None,
        command: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, Any]]:
        """Implement standard LangGraph ``POST /threads/{thread_id}/runs/stream`` SSE tuples."""
        sess = self._get_session(thread_id)
        payload = self._build_invocation_payload(thread_id, input_data=input_data, command=command)
        run_uid = str(uuid.uuid4())
        sse_events: List[Tuple[str, Any]] = [("metadata", {"run_id": run_uid, "attempt": 1})]
        last_values: Dict[str, Any] = {}
        for chunk in sess["graph"].stream(payload, config=sess["config"], stream_mode="values"):
            if isinstance(chunk, dict):
                last_values = dict(chunk)
                sse_events.append(("values", _to_json_safe(last_values)))
        snap = sess["graph"].get_state(sess["config"])
        snap_vals = getattr(snap, "values", None)
        if isinstance(snap_vals, dict):
            merged = dict(snap_vals)
            merged.update(last_values)
            last_values = merged
        sess["last_out"] = last_values
        sess["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        sse_events.append(("end", None))
        return sse_events

    def get_langgraph_thread(self, thread_id: str) -> Dict[str, Any]:
        """Implement standard LangGraph ``GET /threads/{thread_id}`` shape."""
        sess = self._get_session(thread_id)
        snap = sess["graph"].get_state(sess["config"])
        intr = self._extract_interrupt(sess.get("last_out") or {}, state_snap=snap)
        last_vals = dict(sess.get("last_out") or {})
        snap_vals = getattr(snap, "values", None)
        values = dict(snap_vals) if isinstance(snap_vals, dict) and snap_vals else last_vals
        return {
            "thread_id": thread_id,
            "created_at": sess["created_at"],
            "updated_at": sess["updated_at"],
            "metadata": dict(sess.get("metadata") or {}),
            "status": "interrupted" if intr is not None else "idle",
            "values": _to_json_safe(values),
            "interrupts": {"__interrupt__": [_to_json_safe(intr)]} if intr is not None else {},
        }

    def get_langgraph_thread_state(self, thread_id: str) -> Dict[str, Any]:
        """Implement standard LangGraph ``GET /threads/{thread_id}/state`` shape."""
        sess = self._get_session(thread_id)
        snap = sess["graph"].get_state(sess["config"])
        snap_vals = getattr(snap, "values", None)
        merged: Dict[str, Any] = {}
        if isinstance(snap_vals, dict):
            merged.update(snap_vals)
        if isinstance(sess.get("last_out"), dict):
            merged.update(sess["last_out"])

        tasks_out: List[Dict[str, Any]] = []
        for idx, t in enumerate(getattr(snap, "tasks", None) or ()):
            t_intrs = getattr(t, "interrupts", None) or ()
            tasks_out.append(
                {
                    "id": str(getattr(t, "id", f"task_{idx}")),
                    "name": str(getattr(t, "name", "node")),
                    "error": getattr(t, "error", None),
                    "interrupts": [
                        {
                            "value": _to_json_safe(getattr(item, "value", item)),
                            "id": str(getattr(item, "id", "") or ""),
                        }
                        for item in t_intrs
                    ],
                    "state": None,
                    "result": None,
                }
            )
        next_nodes = [str(n) for n in (getattr(snap, "next", None) or ())]
        ckpt = dict(getattr(snap, "config", {}).get("configurable") or {})
        return {
            "values": _to_json_safe(merged),
            "next": next_nodes,
            "tasks": tasks_out,
            "metadata": dict(getattr(snap, "metadata", None) or {}),
            "created_at": sess["updated_at"],
            "checkpoint": {
                "thread_id": thread_id,
                "checkpoint_ns": str(ckpt.get("checkpoint_ns") or ""),
                "checkpoint_id": ckpt.get("checkpoint_id"),
            },
            "parent_checkpoint": None,
        }

    def close(self) -> None:
        """Close all open SQLite checkpointer connections held by this adapter."""
        with self._lock:
            for sess in self._threads.values():
                try:
                    sess["conn"].close()
                except Exception:
                    pass
            self._threads.clear()
