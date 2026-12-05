"""LangGraph cross-thread persistent memory backed by SqliteStore."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from langgraph.store.sqlite import SqliteStore

_PREF_NAMESPACE = ("user", "default", "preferences")
_PREF_KEY = "research_profile"


class LangGraphMemoryStore:
    """Cross-session user preference & historical topic memory using LangGraph SqliteStore."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self.store = SqliteStore(self._conn)
        if hasattr(self.store, "setup"):
            self.store.setup()

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _load_unlocked(self) -> Dict[str, Any]:
        item = self.store.get(_PREF_NAMESPACE, _PREF_KEY)
        if item is None or not isinstance(item.value, dict):
            return {}
        return dict(item.value)

    def load_preferences(self) -> Dict[str, Any]:
        """Return persisted cross-session preferences (empty dict if none saved yet)."""
        with self._lock:
            return self._load_unlocked()

    def record_session_preferences(
        self,
        *,
        our_product: str,
        target_market: str,
        scenario: str,
        focus_metrics: Sequence[str],
        candidate_skus: Sequence[str],
    ) -> Dict[str, Any]:
        """Merge latest session context into long-term cross-thread LangGraph Store."""
        with self._lock:
            current = self._load_unlocked()
            markets = _dedup_tail(list(current.get("recent_markets") or []), target_market, limit=5)
            metrics = _dedup_tail(list(current.get("preferred_focus_metrics") or []), *focus_metrics, limit=8)
            skus = _dedup_tail(list(current.get("frequent_skus") or []), our_product, *candidate_skus, limit=10)
            updated: Dict[str, Any] = {
                "last_our_product": our_product or current.get("last_our_product") or "",
                "last_scenario": scenario or current.get("last_scenario") or "",
                "recent_markets": markets,
                "preferred_focus_metrics": metrics,
                "frequent_skus": skus,
            }
            self.store.put(_PREF_NAMESPACE, _PREF_KEY, updated)
            return updated

    def format_prompt_hint(self) -> str:
        """Format compact Chinese hint summarizing remembered user preferences."""
        prefs = self.load_preferences()
        if not prefs:
            return ""
        parts: List[str] = []
        if prefs.get("recent_markets"):
            parts.append(f"历史关注价位/市场：{', '.join(prefs['recent_markets'][-2:])}")
        if prefs.get("preferred_focus_metrics"):
            parts.append(f"常用对比维度：{', '.join(prefs['preferred_focus_metrics'][-4:])}")
        if prefs.get("frequent_skus"):
            parts.append(f"近期常看机型：{', '.join(prefs['frequent_skus'][-5:])}")
        return "；".join(parts)


def _dedup_tail(existing: List[str], *new_items: Optional[str], limit: int) -> List[str]:
    out = [x for x in existing if isinstance(x, str) and x.strip()]
    for raw in new_items:
        val = str(raw or "").strip()
        if not val or val in {"目标价位段市场", "PhoneA", "PhoneB", "PhoneC"}:
            continue
        if val in out:
            out.remove(val)
        out.append(val)
    return out[-limit:]
