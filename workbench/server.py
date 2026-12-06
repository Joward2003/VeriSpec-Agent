"""Interactive ThreadingHTTPServer workbench & clarification popup UI."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast
from urllib.parse import urlparse

from langgraph.types import Command

from core.conversation_router import (
    RouterDecision,
    classify_turn_intent,
    run_advisor_turn,
)
from core.db import RunDatabase
from core.env import LocalIsolatedEnv, create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.intent import (
    _extract_models,
    assign_scenario_candidate_skus,
    build_scenario_sub_questions,
    is_hypothetical_concept_sku,
)
from core.llm import StructuredLLMClient, llm_stream_context
from core.memory import LangGraphMemoryStore
from core.research_agent import AutonomousResearchAgent
from core.schemas import (
    AuditTrailExport,
    ResearchBrief,
    ResearchPlan,
    ResearchScenario,
    WrittenReport,
)
from core.search import AuthoritativeSourceSearcher
from core.synthesizer import SCENARIO_LABELS, build_report_sections
from core.writer_agent import ReportWriterAgent
from workbench.exporter import export_workbench_html
from workbench.office_exporter import export_report_docx, export_worksheets_xlsx
from workbench.protocol_adapter import LangGraphProtocolAdapter

_VERSION_RE = re.compile(r"_v(\d+)\.")
_ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _extract_version_num(path: Path) -> int:
    m = _VERSION_RE.search(path.name)
    return int(m.group(1)) if m else 0


def _pick_latest_export(exports_dir: Path, patterns: Sequence[str]) -> Optional[Path]:
    if not exports_dir.is_dir():
        return None
    for pat in patterns:
        matches = list(exports_dir.glob(pat))
        if matches:
            return max(matches, key=lambda p: (_extract_version_num(p), p.stat().st_mtime))
    return None

_WEB_UI_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VeriSpec · AI 竞品调研与事实审计工作台</title>
  <style>
    :root {
      --bg: #F4F6F9;
      --surface: #FFFFFF;
      --surface-soft: #F8FAFC;
      --surface-tint: #EFF6FF;
      --border: #E2E8F0;
      --border-strong: #CBD5E1;
      --ink: #14243A;
      --ink-2: #334155;
      --muted: #64748B;
      --cobalt: #2459C8;
      --cobalt-hover: #1D4ED8;
      --cyan: #38BDF8;
      --cyan-soft: #E0F2FE;
      --green: #15803D;
      --green-bg: #ECFDF5;
      --green-bd: #BBF7D0;
      --amber: #B47B2B;
      --amber-bg: #FFFBEB;
      --amber-bd: #FDE68A;
      --red: #B91C1C;
      --red-bg: #FEF2F2;
      --red-bd: #FECACA;
      --rail-w: 224px;
      --header-h: 56px;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--ink);
      font-size: 13px;
      line-height: 1.5;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
    .tabular { font-variant-numeric: tabular-nums; }
    button { font: inherit; cursor: pointer; }
    .hidden { display: none !important; }

    /* Global Fixed Top Header (56px) */
    .topbar {
      height: var(--header-h);
      flex: 0 0 var(--header-h);
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      display: grid;
      grid-template-columns: 1fr auto 1fr;
      align-items: center;
      padding: 0 20px;
      gap: 12px;
      z-index: 25;
    }
    .topbar-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
    .brand-lockup { display: inline-flex; align-items: center; gap: 9px; text-decoration: none; flex-shrink: 0; }
    .brand-name {
      font-size: 16px;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: var(--ink);
      line-height: 1;
    }
    .brand-divider { width: 1px; height: 16px; background: var(--border-strong); flex-shrink: 0; }
    .phase-label { font-size: 13px; font-weight: 600; color: var(--ink-2); white-space: nowrap; }
    .run-info {
      font-size: 11px; color: var(--muted); white-space: nowrap;
      overflow: hidden; text-overflow: ellipsis; padding: 2px 8px;
      border-radius: 999px; background: var(--surface-soft); border: 1px solid var(--border);
    }

    .stepper {
      display: flex; align-items: center; gap: 6px;
      background: var(--surface-soft); border: 1px solid var(--border);
      border-radius: 999px; padding: 4px 12px;
    }
    .step-btn {
      display: inline-flex; align-items: center; gap: 5px;
      font-size: 12px; color: var(--muted); font-weight: 500;
      border: 0; background: transparent; padding: 2px 6px; border-radius: 999px;
    }
    .step-btn .dot {
      width: 18px; height: 18px; border-radius: 50%;
      display: inline-flex; align-items: center; justify-content: center;
      font-size: 11px; font-weight: 700;
      background: var(--surface); border: 1px solid var(--border); color: var(--muted);
    }
    .step-btn.done { color: var(--green); }
    .step-btn.done .dot { background: var(--green-bg); border-color: var(--green-bd); color: var(--green); }
    .step-btn.active { color: var(--cobalt); font-weight: 700; background: var(--surface-tint); }
    .step-btn.active .dot { background: var(--cobalt); border-color: var(--cobalt); color: #FFFFFF; }
    .step-sep { color: var(--border-strong); font-size: 11px; }

    .topbar-right { display: flex; align-items: center; justify-content: flex-end; gap: 8px; }
    .status-pill {
      padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 600;
      border: 1px solid var(--border); background: var(--surface-soft); color: var(--ink-2);
    }
    .status-pill.active { background: var(--surface-tint); border-color: #BFDBFE; color: var(--cobalt); }
    .status-pill.warn { background: var(--amber-bg); border-color: var(--amber-bd); color: var(--amber); }
    .status-pill.ok { background: var(--green-bg); border-color: var(--green-bd); color: var(--green); }

    /* Collapsible Left Rail + Main Shell */
    .shell { flex: 1 1 auto; min-height: 0; display: flex; overflow: hidden; }
    .left-rail {
      width: var(--rail-w); flex: 0 0 var(--rail-w);
      background: var(--surface); border-right: 1px solid var(--border);
      display: flex; flex-direction: column; justify-content: space-between;
      overflow: hidden;
      transition: width 150ms ease, flex-basis 150ms ease;
    }
    body.rail-collapsed .left-rail { width: 64px; flex-basis: 64px; }
    .rail-top { padding: 14px 10px; display: flex; flex-direction: column; gap: 6px; }
    .rail-hd { display: flex; align-items: center; justify-content: space-between; padding: 2px 6px 10px; }
    .rail-brand-text { font-size: 12px; font-weight: 700; color: var(--muted); letter-spacing: 0.05em; text-transform: uppercase; }
    .rail-toggle {
      width: 28px; height: 28px; border-radius: 6px; border: 1px solid var(--border);
      background: var(--surface-soft); color: var(--ink-2);
      display: inline-flex; align-items: center; justify-content: center;
    }
    .rail-toggle:hover { border-color: var(--cobalt); color: var(--cobalt); }
    .nav-btn {
      width: 100%; border: 1px solid transparent; background: transparent; color: var(--ink-2);
      border-radius: 8px; padding: 9px 10px;
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      text-align: left; font-weight: 500; white-space: nowrap;
    }
    .nav-btn:hover { background: var(--surface-soft); }
    .nav-btn.active { background: var(--surface-tint); border-color: #BFDBFE; color: var(--cobalt); font-weight: 700; }
    .nav-left { display: inline-flex; align-items: center; gap: 9px; }
    .nav-badge {
      font-size: 11px; padding: 1px 7px; border-radius: 999px;
      background: var(--surface-soft); border: 1px solid var(--border); color: var(--muted);
    }
    .nav-btn.active .nav-badge { background: var(--cobalt); border-color: var(--cobalt); color: #FFFFFF; }
    .rail-resume-btn {
      margin-top: 8px; width: 100%; padding: 7px 10px; border-radius: 8px;
      border: 1px dashed #93C5FD; background: #F0F9FF; color: var(--cobalt);
      font-size: 12px; font-weight: 600; text-align: left;
      display: flex; align-items: center; justify-content: space-between;
    }
    .rail-sessions {
      flex: 1 1 auto; min-height: 0; overflow-y: auto;
      padding: 10px 10px; border-top: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 4px;
    }
    .rail-sessions-hd {
      font-size: 11px; font-weight: 700; color: var(--muted);
      padding: 2px 6px 4px; letter-spacing: 0.04em;
    }
    .rail-session-list { display: flex; flex-direction: column; gap: 3px; }
    .rail-session-item {
      width: 100%; border: 1px solid transparent; background: transparent;
      border-radius: 7px; padding: 7px 9px; text-align: left;
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      color: var(--ink-2); font-size: 12px; cursor: pointer;
    }
    .rail-session-item:hover { background: var(--surface-soft); }
    .rail-session-item.active {
      background: var(--surface-tint); border-color: #BFDBFE; color: var(--cobalt); font-weight: 600;
    }
    .rail-session-title {
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1 1 auto; min-width: 0;
    }
    .rail-session-ver {
      font-size: 10px; padding: 1px 5px; border-radius: 999px;
      background: var(--surface-soft); border: 1px solid var(--border); color: var(--muted); flex: 0 0 auto;
    }
    body.rail-collapsed .rail-brand-text,
    body.rail-collapsed .nav-label,
    body.rail-collapsed .nav-badge,
    body.rail-collapsed .rail-resume-btn,
    body.rail-collapsed .rail-sessions,
    body.rail-collapsed .rail-foot-detail { display: none; }
    body.rail-collapsed .rail-hd { justify-content: center; }
    body.rail-collapsed .nav-btn { justify-content: center; padding: 9px 6px; }
    .rail-foot { padding: 12px 14px; border-top: 1px solid var(--border); background: var(--surface-soft); font-size: 11px; color: var(--muted); }

    .main-area {
      flex: 1 1 auto; min-width: 0; min-height: 0;
      display: flex; flex-direction: column; overflow: hidden;
    }

    /* ==================== VIEW 1: FULL-BLEED HERO LANDING ==================== */
    .hero-wrap {
      flex: 1 1 auto; min-height: 0; width: 100%; height: 100%;
      display: flex; flex-direction: column;
      padding: 0;
      background: #FFFFFF;
      overflow: hidden;
    }
    .hero-card {
      width: 100%; flex: 1 1 auto; min-height: 0;
      background: linear-gradient(180deg, #F6FAFF 0%, #FFFFFF 46%, #FFFFFF 100%);
      border: 0;
      border-radius: 0;
      box-shadow: none;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .hero-body {
      flex: 1 1 auto; min-height: 0; overflow-y: auto;
      padding: 24px 48px 18px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
    }
    .hero-svg-box {
      width: 100%; max-width: 600px;
      display: flex; justify-content: center; margin-bottom: 10px;
    }
    .hero-img {
      width: min(560px, 76%);
      max-height: 280px;
      height: auto;
      object-fit: contain;
      mix-blend-mode: multiply;
      display: block;
    }
    .hero-eyebrow {
      font-size: 12px; font-weight: 700; letter-spacing: 0.06em;
      text-transform: uppercase; color: var(--cobalt); margin-bottom: 8px;
    }
    .hero-title {
      margin: 0;
      font-size: clamp(26px, 3.2vw, 38px);
      font-weight: 800;
      line-height: 1.16;
      letter-spacing: -0.025em;
      color: var(--ink);
      max-width: 720px;
    }
    .hero-sub {
      margin: 10px 0 18px;
      font-size: 14px;
      color: var(--muted);
      max-width: 640px;
      line-height: 1.6;
    }
    .starter-pills {
      display: flex; flex-wrap: wrap; justify-content: center; gap: 8px;
      max-width: 820px; margin-bottom: 4px;
    }
    .starter-pill {
      padding: 7px 14px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink-2);
      font-size: 12px;
      font-weight: 500;
      transition: all 120ms ease;
    }
    .starter-pill:hover {
      border-color: var(--cobalt);
      background: var(--surface-tint);
      color: var(--cobalt);
    }

    /* Signature Bottom Prompt Bar */
    .composer-dock {
      flex: 0 0 auto;
      border-top: 1px solid var(--border);
      background: #FFFFFF;
      padding: 14px 32px 18px;
    }
    .composer-bar-inner {
      max-width: 920px;
      width: 100%;
      margin: 0 auto;
      border: 1.5px solid var(--border-strong);
      border-radius: 14px;
      padding: 6px 8px 6px 16px;
      background: #FFFFFF;
      box-shadow: 0 6px 20px rgba(20, 36, 58, 0.06);
      display: flex;
      align-items: flex-end;
      gap: 10px;
    }
    .composer-input {
      flex: 1 1 auto;
      border: 0;
      outline: none;
      resize: none;
      font-family: inherit;
      font-size: 14px;
      line-height: 22px;
      color: var(--ink);
      background: transparent;
      min-height: 34px;
      max-height: 188px;
      padding: 6px 8px;
      overflow-y: hidden;
      word-break: break-word;
    }
    .composer-input::placeholder { color: #94A3B8; }
    .wand-btn {
      width: 44px; height: 44px; flex: 0 0 44px;
      border-radius: 10px; border: 0;
      background: var(--ink); color: #FFFFFF;
      display: inline-flex; align-items: center; justify-content: center;
      box-shadow: 0 4px 12px rgba(20, 36, 58, 0.18);
      transition: background 120ms ease, transform 80ms ease;
    }
    .wand-btn:hover { background: var(--cobalt); transform: translateY(-1px); }

    /* ==================== VIEW 2: CONVERSATIONAL CHAT FLOW ==================== */
    .chat-shell {
      flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column;
      background: var(--bg);
    }
    .chat-feed {
      flex: 1 1 auto; min-height: 0; overflow-y: auto;
      padding: 22px 24px 28px;
    }
    .chat-stream {
      width: min(880px, 100%);
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .msg-row { display: flex; gap: 12px; align-items: flex-start; }
    .msg-row.user { justify-content: flex-end; }
    .msg-avatar {
      width: 32px; height: 32px; border-radius: 8px; flex: 0 0 32px;
      display: inline-flex; align-items: center; justify-content: center;
      background: var(--surface); border: 1px solid var(--border);
    }
    .msg-bubble {
      max-width: min(740px, 88%);
      border-radius: 14px;
      padding: 14px 18px;
      box-shadow: 0 2px 8px rgba(20, 36, 58, 0.05);
    }
    .msg-row.user .msg-bubble {
      background: var(--ink);
      color: #FFFFFF;
      border-bottom-right-radius: 4px;
      font-size: 14px;
    }
    .msg-row.ai .msg-bubble {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--ink);
      border-top-left-radius: 4px;
      width: min(740px, 100%);
    }
    .ai-bubble-hd {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid var(--border);
    }
    .ai-title { font-weight: 700; font-size: 13px; color: var(--ink); display: inline-flex; align-items: center; gap: 8px; }
    .scenario-tag {
      font-size: 11px; font-weight: 700; padding: 2px 9px; border-radius: 999px;
      background: var(--cyan-soft); color: #0369A1; border: 1px solid #BAE6FD;
    }

    /* ChatGPT-Style Ephemeral Bottom Clarification Drawer */
    .clarify-drawer {
      flex: 0 0 auto;
      padding: 0 24px 10px;
      animation: drawerSlideUp 180ms cubic-bezier(0.16, 1, 0.3, 1);
    }
    @keyframes drawerSlideUp {
      from { opacity: 0; transform: translateY(14px); }
      to { opacity: 1; transform: translateY(0); }
    }
    .clarify-card {
      width: min(880px, 100%);
      margin: 0 auto;
      background: var(--surface);
      border: 1px solid var(--border-strong);
      border-radius: 14px;
      box-shadow: 0 -6px 28px rgba(20, 36, 58, 0.10);
      overflow: hidden;
    }
    .clarify-progress-track { height: 3px; background: var(--surface-soft); width: 100%; }
    .clarify-progress-fill { height: 100%; background: var(--cobalt); transition: width 180ms ease; }
    .clarify-hd {
      padding: 10px 16px 6px;
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
    }
    .clarify-step-tag {
      font-size: 11px; font-weight: 700; color: var(--cobalt);
      background: var(--surface-tint); border: 1px solid #BFDBFE;
      padding: 2px 9px; border-radius: 999px;
    }
    .clarify-icon-btn {
      border: 1px solid var(--border); background: var(--surface-soft); color: var(--muted);
      border-radius: 6px; padding: 3px 9px; font-size: 12px;
    }
    .clarify-icon-btn:hover { color: var(--ink); border-color: var(--border-strong); }
    .clarify-q-title {
      padding: 2px 16px 10px;
      font-size: 14px; font-weight: 700; color: var(--ink);
    }
    .clarify-opts { padding: 0 16px 12px; display: flex; flex-direction: column; gap: 6px; }
    .clarify-opt-btn {
      width: 100%; text-align: left;
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 9px 12px; border-radius: 9px;
      border: 1px solid var(--border); background: var(--surface-soft);
      color: var(--ink); font-size: 13px; transition: all 120ms ease;
    }
    .clarify-opt-btn:hover {
      border-color: var(--cobalt); background: var(--surface-tint); color: var(--cobalt);
    }
    .clarify-opt-left { display: inline-flex; align-items: center; gap: 10px; min-width: 0; }
    .clarify-opt-num {
      width: 22px; height: 22px; border-radius: 6px; flex-shrink: 0;
      background: var(--surface); border: 1px solid var(--border);
      font-size: 11px; font-weight: 700; color: var(--muted);
      display: inline-flex; align-items: center; justify-content: center;
    }
    .clarify-opt-btn:hover .clarify-opt-num {
      background: var(--cobalt); border-color: var(--cobalt); color: #FFFFFF;
    }
    .clarify-custom-row {
      padding: 0 16px 12px;
      display: flex; gap: 8px; align-items: center;
    }
    .clarify-custom-row input {
      flex: 1 1 auto; padding: 7px 11px; border-radius: 8px;
      border: 1px solid var(--border-strong); background: var(--surface); font-size: 12px; margin: 0;
    }
    .warn-box {
      padding: 10px 13px; border-radius: 8px;
      background: var(--amber-bg); border: 1px solid var(--amber-bd);
      color: #78350F; font-size: 12px; line-height: 1.6;
    }
    @keyframes verispecShimmer {
      0% { background-position: 200% 0; }
      100% { background-position: -200% 0; }
    }
    @keyframes verispecPulse {
      0%, 100% { transform: scale(1); opacity: 0.95; }
      50% { transform: scale(1.25); opacity: 0.45; }
    }
    .thinking-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 10px 12px; border-radius: 9px; cursor: pointer; user-select: none;
      background: #F8FAFF; border: 1px solid #BFDBFE; margin-bottom: 8px;
    }
    .thinking-bar:hover { border-color: var(--cobalt); }
    .thinking-left { display: flex; align-items: center; gap: 9px; min-width: 0; flex: 1 1 auto; }
    .thinking-dot {
      width: 8px; height: 8px; border-radius: 999px; background: var(--cobalt); flex-shrink: 0;
      animation: verispecPulse 1.4s ease-in-out infinite;
    }
    .thinking-text {
      font-size: 13px; font-weight: 600;
      background: linear-gradient(90deg, #1E3A8A 0%, #3B82F6 48%, #1E3A8A 100%);
      background-size: 200% 100%;
      -webkit-background-clip: text; background-clip: text; color: transparent;
      animation: verispecShimmer 2.4s linear infinite;
    }
    .thinking-hint { font-size: 11px; color: var(--muted); white-space: nowrap; flex-shrink: 0; }

    /* Plan checklist inside AI bubble */
    .codex-q-title { font-weight: 700; font-size: 13px; color: var(--ink); margin-bottom: 8px; }
    .codex-opt {
      display: flex; align-items: center; gap: 10px;
      padding: 8px 11px; margin-bottom: 6px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--surface);
      cursor: pointer; transition: border-color 120ms ease, background 120ms ease;
    }
    .codex-opt:hover { border-color: #93C5FD; background: #F8FAFF; }
    .codex-opt-num {
      width: 20px; height: 20px; border-radius: 5px;
      background: var(--surface-soft); border: 1px solid var(--border);
      font-size: 11px; font-weight: 700; color: var(--muted);
      display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    }
    .codex-custom-input {
      width: 100%; padding: 8px 10px; border-radius: 7px;
      border: 1px solid var(--border-strong); background: var(--surface);
      font-size: 12px; margin-top: 4px;
    }

    /* Deliverable Footer at Bottom of Final AI Bubble */
    .bubble-cta-footer {
      margin-top: 14px; padding-top: 12px; border-top: 1px dashed var(--border-strong);
      display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    }
    .chat-bottom-bar {
      flex: 0 0 auto;
      background: var(--surface);
      border-top: 1px solid var(--border);
      padding: 10px 24px;
    }
    .chat-bottom-inner {
      width: min(880px, 100%); margin: 0 auto;
      display: flex; align-items: flex-end; gap: 10px;
      border: 1px solid var(--border-strong); border-radius: 12px;
      padding: 6px 8px 6px 14px; background: var(--surface-soft);
    }

    /* Shared Buttons, Tables, Badges */
    .btn {
      border: 1px solid var(--border-strong); background: var(--surface); color: var(--ink);
      padding: 7px 14px; border-radius: 8px; font-weight: 600; font-size: 13px;
      text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
    }
    .btn:hover { background: var(--surface-soft); }
    .btn-primary { background: var(--cobalt); color: #FFFFFF; border-color: var(--cobalt); }
    .btn-primary:hover { background: var(--cobalt-hover); }
    .sub-muted { font-size: 12px; color: var(--muted); }
    table.plan-table { width: 100%; border-collapse: collapse; font-size: 12px; margin: 8px 0 12px; }
    table.plan-table th, table.plan-table td {
      padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left;
    }
    table.plan-table th { background: var(--surface-soft); color: var(--muted); font-weight: 700; font-size: 11px; }
    .metric-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; }
    .metric-chip {
      padding: 4px 10px; border-radius: 8px; background: var(--surface-soft);
      border: 1px solid var(--border); font-size: 12px; color: var(--ink-2);
    }
    .step-check-list { display: flex; flex-direction: column; gap: 6px; margin: 10px 0; }
    .step-check-item {
      display: flex; align-items: center; gap: 8px; padding: 6px 10px;
      border-radius: 7px; background: var(--green-bg); border: 1px solid var(--green-bd);
      font-size: 12px; color: var(--ink);
    }

    /* Collapsible Agent Thinking / Code / CLI Trace Panel */
    details.trace-panel {
      margin: 10px 0 12px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: #F8FAFC;
      overflow: hidden;
    }
    details.trace-panel > summary {
      cursor: pointer;
      padding: 9px 13px;
      font-size: 12.5px;
      font-weight: 700;
      color: var(--ink-2);
      display: flex;
      align-items: center;
      justify-content: space-between;
      user-select: none;
      list-style: none;
    }
    details.trace-panel > summary::-webkit-details-marker { display: none; }
    details.trace-panel[open] > summary { border-bottom: 1px solid var(--border); background: #F1F5F9; }
    .trace-body { padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
    @keyframes verispecSpin {
      from { transform: rotate(0deg); }
      to { transform: rotate(360deg); }
    }
    .mini-spin {
      width: 10px; height: 10px; border-radius: 999px;
      border: 1.5px solid #93C5FD; border-top-color: var(--cobalt);
      display: inline-block; animation: verispecSpin 0.8s linear infinite;
    }
    details.trace-step-card {
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface);
      overflow: hidden;
    }
    details.trace-step-card[data-status="running"] {
      border-color: #93C5FD;
      box-shadow: 0 0 0 2px rgba(36, 89, 200, 0.08);
    }
    details.trace-step-card[data-status="error"] {
      border-color: #FCA5A5;
    }
    details.trace-step-card > summary.trace-step-summary {
      cursor: pointer;
      padding: 8px 11px;
      font-size: 12px;
      font-weight: 700;
      color: var(--ink);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      user-select: none;
      list-style: none;
    }
    details.trace-step-card > summary.trace-step-summary::-webkit-details-marker { display: none; }
    details.trace-step-card > summary.trace-step-summary:hover { background: #F8FAFC; }
    .trace-summary-left {
      display: flex; align-items: center; gap: 7px; min-width: 0; flex: 1 1 auto;
    }
    .trace-summary-right {
      display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0;
    }
    .trace-status-pill {
      display: inline-flex; align-items: center; gap: 4px;
      padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; flex-shrink: 0;
    }
    .trace-status-pill.running { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
    .trace-status-pill.success { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
    .trace-status-pill.error { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
    .trace-cmd-inline {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px; font-weight: 500; color: var(--muted);
      background: #F1F5F9; padding: 1px 6px; border-radius: 4px;
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 300px;
    }
    .trace-chevron { font-size: 11px; color: var(--muted); transition: transform 0.15s ease; }
    details.trace-step-card[open] .trace-chevron { transform: rotate(180deg); }
    .trace-step-detail {
      padding: 9px 11px; border-top: 1px solid var(--border); background: #F8FAFC;
      display: flex; flex-direction: column; gap: 8px;
    }
    .trace-term-label {
      font-size: 11px; font-weight: 700; color: var(--muted);
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      margin-bottom: 3px;
    }
    .trace-step {
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface);
      padding: 9px 11px;
    }
    .trace-step-hd {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      font-size: 12px; font-weight: 700; color: var(--ink); margin-bottom: 6px;
    }
    .trace-badge {
      padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
      background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;
    }
    .trace-badge.shell { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
    .trace-badge.python { background: #FEF3C7; color: #B45309; border-color: #FDE68A; }
    .trace-badge.reasoning { background: #F5F3FF; color: #6D28D9; border-color: #DDD6FE; }
    .trace-code, .trace-output {
      margin: 0; padding: 8px 10px; border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11.5px; line-height: 1.55; white-space: pre-wrap; word-break: break-word;
      max-height: 260px; overflow: auto;
    }
    .trace-code { background: #0F172A; color: #E2E8F0; }
    .trace-output { background: #FFFFFF; color: #334155; border: 1px solid var(--border); }
    .error-box {
      padding: 12px 14px; border-radius: 9px;
      background: var(--red-bg); border: 1px solid var(--red-bd);
      color: #991B1B; font-size: 13px; line-height: 1.65;
    }

    /* ==================== VIEW 3: REVIEW QUEUE WORKBENCH ==================== */
    .review-shell { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; overflow: hidden; }
    .queue-bar {
      flex: 0 0 auto; background: var(--surface); border-bottom: 1px solid var(--border);
      padding: 8px 18px; display: flex; align-items: center; justify-content: space-between; gap: 10px;
      overflow-x: auto;
    }
    .queue-tabs { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    .queue-tab {
      padding: 5px 11px; border-radius: 999px; border: 1px solid var(--border);
      background: var(--surface-soft); color: var(--ink-2); font-size: 12px; font-weight: 600;
    }
    .queue-tab.active { background: var(--ink); color: #FFFFFF; border-color: var(--ink); }
    .human-gate-bar {
      flex: 0 0 auto; padding: 9px 18px; background: var(--amber-bg); border-bottom: 1px solid var(--amber-bd);
      display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    }
    .workbench-frame { flex: 1 1 auto; width: 100%; min-height: 480px; border: 0; background: #FFFFFF; }
    .export-footer {
      flex: 0 0 52px; background: var(--surface); border-top: 1px solid var(--border);
      padding: 0 18px; display: flex; align-items: center; justify-content: space-between; gap: 10px;
    }
    .export-actions { display: flex; align-items: center; gap: 10px; position: relative; }
    .export-menu {
      position: absolute; right: 0; bottom: calc(100% + 8px); width: 240px;
      background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
      box-shadow: 0 10px 24px rgba(20,36,58,0.12); padding: 6px; display: none; z-index: 35;
    }
    .export-menu.open { display: block; }
    .menu-item {
      width: 100%; text-align: left; border: 0; background: transparent;
      padding: 8px 10px; border-radius: 6px; font-size: 12px; color: var(--ink); display: block; text-decoration: none;
    }
    .menu-item:hover { background: var(--surface-tint); color: var(--cobalt); }

    /* ==================== VIEW 4: HISTORY REPORTS MASTER-DETAIL ==================== */
    .history-shell {
      flex: 1 1 auto; min-height: 0;
      display: grid; grid-template-columns: 330px 1fr;
      overflow: hidden;
    }
    .history-list-pane {
      background: var(--surface); border-right: 1px solid var(--border);
      display: flex; flex-direction: column; min-height: 0;
    }
    .history-search-hd {
      padding: 12px 14px; border-bottom: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 8px;
    }
    .history-search-input {
      width: 100%; padding: 7px 10px; border-radius: 7px; border: 1px solid var(--border-strong);
      font-size: 12px; background: var(--surface-soft);
    }
    .history-list-scroll { flex: 1 1 auto; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 8px; }
    .report-card {
      padding: 11px 12px; border-radius: 9px; border: 1px solid var(--border);
      background: var(--surface); cursor: pointer; text-align: left; width: 100%;
    }
    .report-card:hover { border-color: var(--border-strong); background: var(--surface-soft); }
    .report-card.active { border-color: var(--cobalt); background: var(--surface-tint); }
    .history-preview-pane { display: flex; flex-direction: column; min-height: 0; background: var(--bg); }
    .history-preview-hd {
      flex: 0 0 auto; background: var(--surface); border-bottom: 1px solid var(--border);
      padding: 10px 18px; display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    }
    #history-preview-frame { flex: 1 1 auto; width: 100%; border: 0; background: #FFFFFF; min-height: 460px; }

    /* Modal Backdrop preserved for compatibility */
    .modal-backdrop {
      position: fixed; inset: 0; background: rgba(15, 23, 42, 0.45);
      display: none; align-items: center; justify-content: center; z-index: 50;
    }
    .modal-backdrop.open { display: flex; }
    .modal {
      background: var(--surface); width: min(640px, 92vw); max-height: 85vh; overflow-y: auto;
      border-radius: 10px; padding: 20px; border: 1px solid var(--border);
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.25);
    }

    @media (max-width: 960px) {
      .history-shell { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <!-- Fixed 56px Global Topbar with VeriSpec SVG Logo + Wordmark -->
  <header class="topbar">
    <div class="topbar-left">
      <div class="brand-lockup" aria-label="VeriSpec">
        <svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
          <rect width="28" height="28" rx="7" fill="#14243A"/>
          <circle cx="13" cy="13" r="6.5" stroke="#38BDF8" stroke-width="2"/>
          <path d="M10.4 13.1L12.3 15L16.1 10.9" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M18 18L21.5 21.5" stroke="#38BDF8" stroke-width="2.2" stroke-linecap="round"/>
        </svg>
        <span class="brand-name">VeriSpec</span>
      </div>
      <span class="brand-divider"></span>
      <span class="phase-label" id="topbar-phase">新建调研</span>
      <span class="run-info mono" id="run-info">就绪</span>
    </div>

    <nav class="stepper" aria-label="调研阶段">
      <button type="button" class="step-btn active" data-stage="new"><span class="dot">1</span>需求</button>
      <span class="step-sep">→</span>
      <button type="button" class="step-btn" data-stage="plan"><span class="dot">2</span>计划</button>
      <span class="step-sep">→</span>
      <button type="button" class="step-btn" data-stage="exec"><span class="dot">3</span>执行</button>
      <span class="step-sep">→</span>
      <button type="button" class="step-btn" data-stage="review"><span class="dot">4</span>成稿</button>
    </nav>

    <div class="topbar-right">
      <span class="status-pill" id="status-pill">就绪</span>
    </div>
  </header>

  <div class="shell">
    <!-- Collapsible Left Sidebar -->
    <aside class="left-rail">
      <div class="rail-top">
        <div class="rail-hd">
          <span class="rail-brand-text">VeriSpec</span>
          <button type="button" class="rail-toggle" id="rail-toggle-btn" title="折叠导航 ([)">⇄</button>
        </div>

        <button type="button" class="nav-btn active" data-side="new">
          <span class="nav-left"><span>✦</span><span class="nav-label">新建调研</span></span>
        </button>
        <button type="button" class="nav-btn" data-side="history">
          <span class="nav-left"><span>☷</span><span class="nav-label">历史报告</span></span>
          <span class="nav-badge tabular" id="history-count-badge">0</span>
        </button>

        <button type="button" class="rail-resume-btn hidden" id="rail-back-to-chat">
          <span>💬 返回当前对话</span>
          <span>→</span>
        </button>
      </div>

      <div class="rail-sessions">
        <div class="rail-sessions-hd">历史对话</div>
        <div id="sidebar-session-list" class="rail-session-list">
          <div class="sub-muted" style="font-size:11px;padding:4px 6px;">暂无历史对话</div>
        </div>
      </div>

      <div class="rail-foot">
        <div class="rail-foot-detail">
          <div>VeriSpec · 本地研究工作台</div>
          <div id="rail-active-run" class="mono">当前会话：—</div>
        </div>
      </div>
    </aside>

    <main class="main-area">
      <!-- ==================== VIEW 1: HERO LANDING (p2 inspired) ==================== -->
      <section id="stage-hero" class="hero-wrap">
        <div class="hero-card">
          <div class="hero-body">
            <!-- Generated Editorial Illustration: Smartphone Market Research -->
            <div class="hero-svg-box">
              <img src="/assets/hero_research.png" alt="VeriSpec 手机市场调研" class="hero-img"/>
            </div>

            <div class="hero-eyebrow">VeriSpec · 智能手机竞品研究工作台</div>
            <h1 class="hero-title">一句话描述需求，快速生成可验证的竞品报告</h1>
            <p class="hero-sub">
              告诉我们你要对比的机型或业务问题，系统自动判定研究场景、抓取官方参数与口碑数据，输出结构化研究报告、Excel 核算底稿与 Word 正式报告。
            </p>

            <div class="starter-pills">
              <button type="button" class="starter-pill" onclick="fillAndRun('对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑')">
                三旗舰对比：高刷与价差口碑
              </button>
              <button type="button" class="starter-pill" onclick="fillAndRun('Xiaomi 15 最近表现不佳，帮我看看怎么回事')">
                模糊需求演示（触发场景澄清）
              </button>
              <button type="button" class="starter-pill" onclick="fillAndRun('我们准备立项一款 4000 元档新机，对标 Xiaomi 15 和 vivo X200 评估配置梯度')">
                新品立项：四千元档配置梯度规划
              </button>
            </div>
          </div>

          <div class="composer-dock">
            <div class="composer-bar-inner">
              <textarea id="raw-request" class="composer-input" rows="1" placeholder="输入你的竞品调研需求，例如：对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO 与价差..."></textarea>
              <button type="button" class="wand-btn" id="hero-submit-btn" onclick="startRun()" title="开始调研 (Enter)">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                  <path d="M15 4V2"/>
                  <path d="M15 16v-2"/>
                  <path d="M8 9h2"/>
                  <path d="M20 9h2"/>
                  <path d="M17.8 11.8L19 13"/>
                  <path d="M15 9h0"/>
                  <path d="M17.8 6.2L19 5"/>
                  <path d="M3 21l9-9"/>
                  <path d="M12.2 6.2L11 5"/>
                </svg>
              </button>
            </div>
          </div>
        </div>
      </section>

      <!-- ==================== VIEW 2: CONVERSATIONAL CHAT FLOW ==================== -->
      <section id="stage-chat" class="chat-shell hidden">
        <div class="chat-feed" id="chat-feed">
          <div class="chat-stream" id="chat-stream"></div>
        </div>
        <!-- ChatGPT-style Ephemeral Bottom Clarification Drawer (disappears after submit) -->
        <div id="clarify-drawer" class="clarify-drawer hidden" aria-live="polite"></div>
        <div class="chat-bottom-bar">
          <div class="chat-bottom-inner">
            <textarea id="chat-follow-input" class="composer-input" rows="1" placeholder="继续自由提问探讨、补充方向，或要求修改报告…"></textarea>
            <button type="button" class="wand-btn" style="width:36px;height:36px;flex-basis:36px;border-radius:8px;" id="chat-send-btn" title="发送">
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M3 21l9-9"/>
                <path d="M15 4V2"/><path d="M15 16v-2"/><path d="M8 9h2"/><path d="M20 9h2"/>
              </svg>
            </button>
          </div>
        </div>
      </section>

      <!-- ==================== VIEW 3: HISTORY REPORTS MASTER-DETAIL ==================== -->
      <section id="tab-history" class="history-shell hidden">
        <aside class="history-list-pane">
          <div class="history-search-hd">
            <div style="display:flex;align-items:center;justify-content:space-between;">
              <strong style="font-size:14px;">历史报告库</strong>
              <button type="button" class="btn" id="refresh-history-btn" style="padding:3px 9px;font-size:12px;">刷新</button>
            </div>
            <input type="text" id="history-filter-input" class="history-search-input" placeholder="按机型、场景或 Run ID 筛选…"/>
          </div>
          <div class="history-list-scroll" id="history-list-scroll">
            <div class="sub-muted" style="padding:12px;">正在加载历史报告…</div>
          </div>
        </aside>

        <div class="history-preview-pane">
          <div class="history-preview-hd">
            <div>
              <strong id="history-preview-title" style="font-size:14px;">选择左侧任意历史报告以预览与导出</strong>
              <div id="history-preview-meta" class="sub-muted mono">—</div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <button type="button" class="btn hidden" id="hist-open-chat">查看对话记录</button>
              <a class="btn hidden" id="hist-dl-xlsx" href="#" download>导出底稿 (.xlsx)</a>
              <a class="btn btn-primary hidden" id="hist-dl-docx" href="#" download>导出报告 (.docx)</a>
              <a class="btn hidden" id="hist-dl-json" href="#" download>导出 JSON</a>
              <a class="btn hidden" id="hist-open-tab" href="#" target="_blank">新标签页打开 ↗</a>
            </div>
          </div>
          <iframe id="history-preview-frame" title="历史报告预览"></iframe>
        </div>
      </section>
    </main>
  </div>

  <!-- Preserved Modal Backdrop for DOM backward compatibility -->
  <div class="modal-backdrop" id="modal-backdrop">
    <div class="modal" id="modal-content"></div>
  </div>

  <script>
    const SCENARIO_ZH = {
      feature_launch: "功能上线",
      new_product_pitch: "新品立项",
      new_product_planning: "新品立项",
      post_launch_review: "上市后复盘",
      "功能上线": "功能上线",
      "新品立项": "新品立项",
      "上市后复盘": "上市后复盘"
    };

    let currentRunId = null;
    let activeCompletedRunId = null;
    let currentSide = "new";
    let historyReports = [];
    let selectedHistoryRunId = null;
    let pendingInterrupt = null;
    let lastRawPrompt = "";
    let lastUserBubbleEl = null;
    let lastLoadingRowEl = null;
    let drawerState = null;

    function syncFollowInputPlaceholder() {
      const inp = document.getElementById("chat-follow-input");
      if (!inp) return;
      if (activeCompletedRunId) {
        inp.placeholder = "对报告有疑问、想闲聊讨论、新增对比机型，或要求修改某章直接发消息…";
      } else {
        inp.placeholder = "可继续提问探讨行情，或说「按以上机型生成研究计划」进入正式调研…";
      }
      document.querySelectorAll("#sidebar-session-list .rail-session-item").forEach((el) => {
        el.classList.toggle("active", el.getAttribute("data-srid") === currentRunId);
      });
    }

    function escapeHtml(str) {
      return String(str == null ? "" : str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function setStatus(msg, tone) {
      const pill = document.getElementById("status-pill");
      pill.textContent = msg;
      pill.className = "status-pill" + (tone ? " " + tone : "");
    }

    function setStepperStage(stage) {
      const order = ["new", "plan", "exec", "review"];
      const idx = order.indexOf(stage);
      document.querySelectorAll(".step-btn").forEach((btn) => {
        const sIdx = order.indexOf(btn.getAttribute("data-stage"));
        btn.classList.remove("active", "done");
        if (sIdx < idx) btn.classList.add("done");
        if (sIdx === idx) btn.classList.add("active");
      });
    }

    function switchView(viewName) {
      currentSide = viewName;
      const titles = { new: "新建调研", chat: "调研对话", history: "历史报告" };
      document.getElementById("topbar-phase").textContent = titles[viewName] || "VeriSpec";
      const navTarget = viewName === "chat" ? "new" : viewName;
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("data-side") === navTarget));

      document.getElementById("stage-hero").classList.toggle("hidden", viewName !== "new");
      document.getElementById("stage-chat").classList.toggle("hidden", viewName !== "chat");
      document.getElementById("tab-history").classList.toggle("hidden", viewName !== "history");
      document.getElementById("rail-back-to-chat").classList.toggle("hidden", !(currentRunId && viewName === "new"));

      if (viewName === "history") {
        loadHistoryReports();
      } else if (viewName === "new") {
        setStepperStage("new");
      }
    }

    function scrollChatBottom() {
      const feed = document.getElementById("chat-feed");
      feed.scrollTop = feed.scrollHeight;
    }

    function appendUserBubble(text) {
      const stream = document.getElementById("chat-stream");
      const row = document.createElement("div");
      row.className = "msg-row user";
      row.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
      stream.appendChild(row);
      lastUserBubbleEl = row.querySelector(".msg-bubble");
      scrollChatBottom();
    }

    function createAiBubble(title, scenarioLabel) {
      const stream = document.getElementById("chat-stream");
      const row = document.createElement("div");
      row.className = "msg-row ai";
      row.innerHTML = `
        <div class="msg-avatar" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 28 28" fill="none">
            <rect width="28" height="28" rx="7" fill="#14243A"/>
            <circle cx="13" cy="13" r="6.5" stroke="#38BDF8" stroke-width="2"/>
            <path d="M10.4 13.1L12.3 15L16.1 10.9" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </div>
        <div class="msg-bubble">
          <div class="ai-bubble-hd">
            <span class="ai-title">VeriSpec AI · ${escapeHtml(title)}</span>
            ${scenarioLabel ? `<span class="scenario-tag">${escapeHtml(scenarioLabel)}</span>` : ""}
          </div>
          <div class="ai-bubble-body"></div>
        </div>
      `;
      stream.appendChild(row);
      scrollChatBottom();
      return row.querySelector(".ai-bubble-body");
    }

    async function refreshSidebarCounts() {
      try {
        const repRes = await fetch("/api/reports");
        if (repRes.ok) {
          const reps = await repRes.json();
          document.getElementById("history-count-badge").textContent = String(reps.length || 0);
          const sessionBox = document.getElementById("sidebar-session-list");
          if (sessionBox) {
            if (!reps.length) {
              sessionBox.innerHTML = `<div class="sub-muted" style="font-size:11px;padding:4px 6px;">暂无历史对话</div>`;
            } else {
              sessionBox.innerHTML = reps.slice(0, 20).map((r) => `
                <button type="button" class="rail-session-item ${r.run_id === currentRunId ? "active" : ""}" data-srid="${escapeHtml(r.run_id)}" title="${escapeHtml(r.title || r.run_id)}">
                  <span class="rail-session-title">${escapeHtml(r.title || r.run_id)}</span>
                  <span class="rail-session-ver tabular">v${escapeHtml(r.report_version || 1)}</span>
                </button>
              `).join("");
              sessionBox.querySelectorAll(".rail-session-item").forEach((btn) => {
                btn.onclick = () => openHistoryChat(btn.getAttribute("data-srid"));
              });
            }
          }
        }
      } catch (_err) {
        // ignore network hiccup on badge sync
      }
    }

    function autoResizeComposer(el) {
      if (!el) return;
      el.style.height = "auto";
      const maxH = 188;
      const scH = el.scrollHeight;
      const nextH = Math.min(Math.max(scH, 34), maxH);
      el.style.height = nextH + "px";
      el.style.overflowY = scH > maxH ? "auto" : "hidden";
      if (scH > maxH && (el.selectionEnd == null || el.selectionEnd >= el.value.length - 2)) {
        el.scrollTop = el.scrollHeight;
      }
    }

    function fillAndRun(txt) {
      const inp = document.getElementById("raw-request");
      inp.value = txt;
      autoResizeComposer(inp);
      startRun();
    }

    function formatAdvisorMarkdown(rawText) {
      const lines = String(rawText || "").split(/\\r?\\n/);
      const out = [];
      let inList = false;
      const fmtInline = (s) => escapeHtml(s).replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
      lines.forEach((line) => {
        const t = line.trim();
        if (!t) {
          if (inList) { out.push("</ul>"); inList = false; }
          return;
        }
        if (t.startsWith("- ") || t.startsWith("* ")) {
          if (!inList) {
            out.push('<ul style="margin:6px 0 8px;padding-left:18px;display:flex;flex-direction:column;gap:5px;">');
            inList = true;
          }
          out.push(`<li style="font-size:14px;line-height:1.75;color:var(--ink-2);">${fmtInline(t.slice(2))}</li>`);
        } else {
          if (inList) { out.push("</ul>"); inList = false; }
          out.push(`<p style="margin:0 0 8px;font-size:14px;line-height:1.8;color:var(--ink-2);">${fmtInline(t)}</p>`);
        }
      });
      if (inList) out.push("</ul>");
      return out.join("");
    }

    function renderChatReplyBubble(data) {
      setStatus("自由交流中 · 未启动深度报告", "ok");
      const badgeTxt = data.can_apply_to_report ? "问答探讨" : "自由探索";
      const body = createAiBubble("研究顾问", badgeTxt);
      let extraHtml = "";
      const sp = data.suggested_plan;
      if (sp && Array.isArray(sp.candidate_skus) && sp.candidate_skus.length) {
        const chipsHtml = sp.candidate_skus.map((sku) => `
          <label style="display:inline-flex;align-items:center;gap:6px;padding:5px 11px;border-radius:999px;background:#FFFFFF;border:1px solid #BFDBFE;font-size:12px;cursor:pointer;">
            <input type="checkbox" name="adv_cand_sku" value="${escapeHtml(sku)}" checked/>
            <span>${escapeHtml(sku)}</span>
          </label>
        `).join("");
        const scenVal = escapeHtml(sp.scenario || "new_product_pitch");
        extraHtml = `
          <div style="margin-top:12px;padding:12px 14px;border-radius:10px;background:var(--surface-soft);border:1px solid var(--border);">
            <div style="font-size:12px;font-weight:700;color:var(--ink);margin-bottom:8px;">参考对比方向（可勾选后生成研究计划，也可直接继续打字聊）</div>
            <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px;">${chipsHtml}</div>
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <select id="adv-scen-sel" style="padding:5px 9px;border-radius:7px;border:1px solid var(--border-strong);font-size:12px;background:#FFFFFF;">
                <option value="new_product_pitch" ${scenVal === "new_product_pitch" ? "selected" : ""}>场景：新品立项</option>
                <option value="feature_launch" ${scenVal === "feature_launch" ? "selected" : ""}>场景：功能上线</option>
                <option value="post_launch_review" ${scenVal === "post_launch_review" ? "selected" : ""}>场景：上市复盘</option>
              </select>
              <button type="button" class="btn btn-primary" id="adv-propose-plan-btn" style="font-size:12px;padding:6px 12px;">基于以上方向生成研究计划 →</button>
            </div>
          </div>
        `;
      } else if (data.can_apply_to_report) {
        extraHtml = `
          <div style="display:flex;justify-content:flex-end;margin-top:10px;">
            <button type="button" class="btn" id="adv-apply-report-btn" style="font-size:12px;padding:5px 11px;">将本轮讨论结论补充进报告 →</button>
          </div>
        `;
      }
      body.innerHTML = `${formatAdvisorMarkdown(data.reply || "")}${extraHtml}`;
      const proposeBtn = body.querySelector("#adv-propose-plan-btn");
      if (proposeBtn && sp) {
        proposeBtn.onclick = () => {
          proposeBtn.disabled = true;
          const pickedSkus = Array.from(body.querySelectorAll('input[name="adv_cand_sku"]:checked')).map((el) => el.value);
          const chosenScen = body.querySelector("#adv-scen-sel").value || sp.scenario || "new_product_pitch";
          const skuText = pickedSkus.length ? pickedSkus.join("、") : (sp.candidate_skus || []).join("、");
          const msg = `请基于以下方向制定正式研究计划：对照 ${skuText}`;
          sendChatTurn(msg, {
            forceAction: "propose_plan",
            planSeed: {
              our_product: sp.our_product || pickedSkus[0] || "",
              scenario: chosenScen,
              core_decision: sp.core_decision || msg
            }
          });
        };
      }
      const applyBtn = body.querySelector("#adv-apply-report-btn");
      if (applyBtn) {
        applyBtn.onclick = () => {
          applyBtn.disabled = true;
          const digest = String(data.reply || "").slice(0, 260);
          sendChatTurn(`请将以下讨论结论补充并优化到当前报告中：${digest}`, { forceAction: "revise_report" });
        };
      }
      scrollChatBottom();
    }

    async function sendChatTurn(text, opts) {
      const clean = String(text || "").trim();
      if (!clean) return;
      const options = opts || {};
      lastRawPrompt = clean;
      closeClarifyDrawer();
      if (!currentRunId) {
        document.getElementById("chat-stream").innerHTML = "";
      }
      switchView("chat");
      if (!currentRunId) setStepperStage("new");
      appendUserBubble(clean);
      const loadingBody = createAiBubble("正在理解您的意图", "思考中");
      lastLoadingRowEl = loadingBody.closest(".msg-row");
      setStatus("正在理解您的意图并准备回复…", "active");

      try {
        const data = await runWithLiveProgress(
          currentRunId,
          loadingBody,
          "/api/chat_turn_async",
          {
            run_id: currentRunId,
            message: clean,
            force_action: options.forceAction || null,
            plan_seed: options.planSeed || null,
            strict_llm: true
          },
          "正在结合上下文理解您的需要…"
        );
        if (data.run_id) {
          currentRunId = data.run_id;
          document.getElementById("run-info").textContent = currentRunId;
          document.getElementById("rail-active-run").textContent = `当前会话：${currentRunId}`;
        }
        if (lastLoadingRowEl) {
          lastLoadingRowEl.remove();
          lastLoadingRowEl = null;
        }
        await refreshSidebarCounts();
        await handleStepResponse(data);
      } catch (err) {
        if (lastLoadingRowEl) {
          lastLoadingRowEl.remove();
          lastLoadingRowEl = null;
        }
        renderErrorBubble("对话处理失败", err && err.message ? err.message : String(err));
      }
    }

    async function startRun(overrideText) {
      const heroInp = document.getElementById("raw-request");
      const raw = (overrideText != null ? overrideText : heroInp.value).trim();
      if (!raw) return;
      if (overrideText == null) {
        heroInp.value = "";
        autoResizeComposer(heroInp);
      }
      currentRunId = null;
      activeCompletedRunId = null;
      syncFollowInputPlaceholder();
      document.getElementById("chat-stream").innerHTML = "";
      await sendChatTurn(raw, {});
    }

    function renderErrorBubble(title, message) {
      setStatus("执行出错", "warn");
      const body = createAiBubble(title || "调用失败", "错误");
      body.innerHTML = `<div class="error-box"><strong>失败原因：</strong><br/>${escapeHtml(message || "未知错误")}</div>`;
      scrollChatBottom();
    }

    function renderTraceRowsHtml(trace, opts) {
      const items = Array.isArray(trace) ? trace : [];
      const options = opts || {};
      const isLive = Boolean(options.isLive);
      const openMap = options.openMap || null;
      const stepLabels = {
        reasoning: "思考推演",
        python: "Python 代码",
        shell: "CLI 命令",
        web_search: "联网检索",
        fetch_url: "网页抓取",
        save_specs: "参数入库",
        finish_research: "研究盘点",
        worksheet_calc: "量化核算",
        manual_supplement: "人工补足",
        manual_choice: "人工决策"
      };
      return items.map((it, idx) => {
        const stType = it.step_type || it.tool_name || "tool";
        const stepId = String(it.step_id || `idx_${idx}`);
        const badgeCls = ["python", "shell", "reasoning"].includes(stType) ? stType : "";
        const label = stepLabels[stType] || stType;
        const stepStatus = it.status || ((it.exit_code != null && Number(it.exit_code) !== 0) ? "error" : "success");
        const isOpen = (openMap && stepId && openMap.has(stepId))
          ? Boolean(openMap.get(stepId))
          : (isLive
              ? (stepStatus === "running" || stepStatus === "error" || idx === items.length - 1)
              : (stepStatus === "error"));

        let statusPill = '<span class="trace-status-pill success">成功</span>';
        if (stepStatus === "running") {
          statusPill = '<span class="trace-status-pill running"><span class="mini-spin"></span>执行中</span>';
        } else if (stepStatus === "error") {
          const codeTxt = it.exit_code != null ? ` (exit ${escapeHtml(it.exit_code)})` : "";
          statusPill = `<span class="trace-status-pill error">失败${codeTxt}</span>`;
        }

        const cmdOrCode = [it.command, it.code].filter(Boolean).join("\\n\\n")
          || (it.tool_args && Object.keys(it.tool_args).length ? JSON.stringify(it.tool_args, null, 2) : "");
        const inlineCmd = (it.command || it.code || "").split(/\\r?\\n/).map((s) => s.trim()).find(Boolean) || "";
        const rawOut = it.terminal_log || it.stdout || "";
        const errOut = it.stderr ? `[stderr]\\n${it.stderr}` : "";
        const termCombined = [rawOut, errOut].filter(Boolean).join("\\n\\n");
        const termStatusTxt = stepStatus === "running"
          ? "RUNNING"
          : (stepStatus === "error"
              ? `FAILED · exit_code=${it.exit_code != null ? it.exit_code : 1}`
              : "SUCCESS · exit_code=0");
        const showTermBlock = stType !== "reasoning" && (Boolean(termCombined) || stepStatus === "running" || Boolean(cmdOrCode));

        return `
          <details class="trace-step-card" data-step-id="${escapeHtml(stepId)}" data-status="${escapeHtml(stepStatus)}" ${isOpen ? "open" : ""}>
            <summary class="trace-step-summary">
              <div class="trace-summary-left">
                ${statusPill}
                <span class="trace-badge ${badgeCls}">${escapeHtml(label)}</span>
                <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(it.title || label)}</span>
                ${inlineCmd ? `<code class="trace-cmd-inline">${escapeHtml(inlineCmd)}</code>` : ""}
              </div>
              <div class="trace-summary-right">
                ${it.round && Number(it.round) > 0 && Number(it.round) < 90 ? `<span class="sub-muted">第 ${escapeHtml(it.round)} 轮</span>` : ""}
                ${it.duration_ms ? `<span class="sub-muted tabular">${escapeHtml(it.duration_ms)}ms</span>` : ""}
                <span class="trace-chevron">▾</span>
              </div>
            </summary>
            <div class="trace-step-detail">
              ${it.reasoning_content ? `<div style="font-size:12.5px;line-height:1.65;color:#4C1D95;background:#FAF5FF;padding:8px 10px;border-radius:6px;white-space:pre-wrap;">${escapeHtml(it.reasoning_content)}</div>` : ""}
              ${cmdOrCode ? `<div><div class="trace-term-label"><span>执行的命令 / 代码</span></div><pre class="trace-code">${escapeHtml(cmdOrCode)}</pre></div>` : ""}
              ${showTermBlock ? `<div><div class="trace-term-label"><span>终端执行输出</span><span class="mono">${escapeHtml(termStatusTxt)}</span></div><pre class="trace-output">${escapeHtml(termCombined || (stepStatus === "running" ? "正在执行中，等待终端输出…" : "(执行成功，无额外标准输出)"))}</pre></div>` : ""}
            </div>
          </details>
        `;
      }).join("");
    }

    function renderAgentTraceCollapsible(trace) {
      const items = Array.isArray(trace) ? trace : [];
      if (!items.length) return "";
      return `
        <details class="trace-panel">
          <summary>
            <span>查看 AI 思考过程、检索命令与代码终端执行明细（共 ${items.length} 步）</span>
            <span class="sub-muted">点击展开 ▾</span>
          </summary>
          <div class="trace-body">${renderTraceRowsHtml(items, { isLive: false })}</div>
        </details>
      `;
    }

    function closeClarifyDrawer() {
      drawerState = null;
      const drawer = document.getElementById("clarify-drawer");
      if (drawer) {
        drawer.classList.add("hidden");
        drawer.innerHTML = "";
      }
    }

    function openClarifyDrawer(questions, message) {
      drawerState = { questions: questions || [], message: message || "", idx: 0, answers: {}, summaryParts: [] };
      renderClarifyDrawerStep();
    }

    function renderClarifyDrawerStep() {
      const drawer = document.getElementById("clarify-drawer");
      if (!drawer || !drawerState || !drawerState.questions.length) return;
      const total = drawerState.questions.length;
      const idx = drawerState.idx;
      const q = drawerState.questions[idx];
      const pct = Math.round(((idx + 1) / total) * 100);

      drawer.innerHTML = `
        <div class="clarify-card">
          <div class="clarify-progress-track">
            <div class="clarify-progress-fill" style="width:${pct}%"></div>
          </div>
          <div class="clarify-hd">
            <div style="display:flex;align-items:center;gap:8px;">
              <span class="clarify-step-tag">快速澄清 ${idx + 1} / ${total}</span>
              <span class="sub-muted">${escapeHtml(drawerState.message || "选择后将自动并入您的提问")}</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              ${idx > 0 ? `<button type="button" class="clarify-icon-btn" id="clarify-prev-btn">← 上一步</button>` : ""}
              <button type="button" class="clarify-icon-btn" id="clarify-close-btn" title="关闭">×</button>
            </div>
          </div>
          <div class="clarify-q-title">${escapeHtml(q.question)}</div>
          <div class="clarify-opts">
            ${(q.options || []).map((opt, oi) => `
              <button type="button" class="clarify-opt-btn" data-opt="${escapeHtml(opt)}">
                <span class="clarify-opt-left">
                  <span class="clarify-opt-num">${oi + 1}</span>
                  <span>${escapeHtml(opt)}</span>
                </span>
                <span style="font-size:12px;color:var(--muted);">→</span>
              </button>
            `).join("")}
          </div>
          ${q.allow_custom ? `
            <div class="clarify-custom-row">
              <input type="text" id="clarify-custom-inp" placeholder="或直接输入自定义说明，回车发送…"/>
              <button type="button" class="btn btn-primary" id="clarify-custom-send" style="padding:6px 12px;font-size:12px;">发送</button>
            </div>
          ` : ""}
        </div>
      `;
      drawer.classList.remove("hidden");

      const chooseAnswer = (val) => {
        const clean = String(val || "").trim();
        if (!clean) return;
        drawerState.answers[q.field] = clean;
        drawerState.summaryParts[idx] = clean;
        if (idx + 1 < total) {
          drawerState.idx += 1;
          renderClarifyDrawerStep();
        } else {
          const finalAnswers = Object.assign({}, drawerState.answers);
          const mergedPrompt = `${lastRawPrompt}（已明确：${drawerState.summaryParts.filter(Boolean).join("；")}）`;
          closeClarifyDrawer();
          if (lastUserBubbleEl) {
            lastUserBubbleEl.textContent = mergedPrompt;
          }
          resumeRun(finalAnswers);
        }
      };

      drawer.querySelectorAll(".clarify-opt-btn").forEach((btn) => {
        btn.onclick = () => chooseAnswer(btn.getAttribute("data-opt"));
      });
      const prevBtn = drawer.querySelector("#clarify-prev-btn");
      if (prevBtn) {
        prevBtn.onclick = () => {
          drawerState.idx = Math.max(0, drawerState.idx - 1);
          renderClarifyDrawerStep();
        };
      }
      drawer.querySelector("#clarify-close-btn").onclick = () => closeClarifyDrawer();
      const customInp = drawer.querySelector("#clarify-custom-inp");
      const customBtn = drawer.querySelector("#clarify-custom-send");
      if (customInp && customBtn) {
        customBtn.onclick = () => chooseAnswer(customInp.value);
        customInp.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            chooseAnswer(customInp.value);
          }
        });
      }
    }

    async function runWithLiveProgress(runId, workingBody, startEndpoint, startPayload, initialPhase) {
      workingBody.innerHTML = `
        <div class="thinking-bar" id="live-thinking-bar">
          <div class="thinking-left">
            <span class="thinking-dot"></span>
            <span class="thinking-text" id="live-thinking-text">${escapeHtml(initialPhase || "VeriSpec 正在思考并开展权威检索与数据分析…")}</span>
          </div>
          <span class="thinking-hint">点击展开/收起实时明细 ▾</span>
        </div>
        <details class="trace-panel live-trace-panel" id="live-trace-details" open>
          <summary>
            <span id="live-trace-summary">实时执行轨迹（等待首批线索返回…）</span>
            <span class="sub-muted">展开/收起</span>
          </summary>
          <div class="trace-body" id="live-trace-body"></div>
        </details>
      `;
      const bar = workingBody.querySelector("#live-thinking-bar");
      const details = workingBody.querySelector("#live-trace-details");
      const textEl = workingBody.querySelector("#live-thinking-text");
      const sumEl = workingBody.querySelector("#live-trace-summary");
      const bodyEl = workingBody.querySelector("#live-trace-body");
      if (bar && details) {
        bar.onclick = () => { details.open = !details.open; };
      }

      const startRes = await fetch(startEndpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(startPayload)
      });
      const startData = await startRes.json();
      if (!startRes.ok || startData.error) {
        throw new Error(startData.error || `HTTP ${startRes.status}`);
      }
      const activeRunId = runId || startData.run_id;
      if (activeRunId && !currentRunId) {
        currentRunId = activeRunId;
        document.getElementById("run-info").textContent = activeRunId;
        document.getElementById("rail-active-run").textContent = `当前会话：${activeRunId}`;
      }

      let lastSeq = -1;
      let renderedCount = 0;
      const userOpenMap = new Map();
      let isRendering = false;
      while (true) {
        await new Promise((resolve) => setTimeout(resolve, 180));
        const progRes = await fetch(`/api/runs/${encodeURIComponent(activeRunId)}/progress`);
        if (!progRes.ok) {
          throw new Error(`进度查询失败 (HTTP ${progRes.status})`);
        }
        const prog = await progRes.json();
        if (prog.phase_text && textEl) {
          textEl.textContent = prog.phase_text;
          setStatus(prog.phase_text, "active");
        }
        const trace = Array.isArray(prog.live_trace) ? prog.live_trace : [];
        const seq = Number(prog.seq || 0);
        if ((seq !== lastSeq || trace.length !== renderedCount) && bodyEl && sumEl) {
          lastSeq = seq;
          renderedCount = trace.length;
          if (renderedCount > 0) {
            const feed = document.getElementById("chat-feed");
            const nearBottom = !feed || (feed.scrollHeight - feed.scrollTop - feed.clientHeight < 150);
            sumEl.textContent = `实时思考、命令执行与终端轨迹（已记录 ${renderedCount} 步，点击单步可展开明细）`;
            isRendering = true;
            bodyEl.innerHTML = renderTraceRowsHtml(trace, { isLive: true, openMap: userOpenMap });
            bodyEl.querySelectorAll("details.trace-step-card[data-step-id]").forEach((det) => {
              det.addEventListener("toggle", () => {
                if (isRendering) return;
                const sid = det.getAttribute("data-step-id");
                if (sid) userOpenMap.set(sid, det.open);
              });
            });
            isRendering = false;
            if (nearBottom) scrollChatBottom();
          }
        }
        if (prog.status === "done") {
          return prog.result;
        }
        if (prog.status === "error") {
          throw new Error(prog.error || "执行失败");
        }
      }
    }

    async function resumeRun(payload, userSummaryText) {
      if (userSummaryText) {
        appendUserBubble(userSummaryText);
      }
      setStepperStage("exec");
      setStatus("VeriSpec 正在检索资料并撰写分析报告…", "active");
      const workingBody = createAiBubble("正在执行竞品调研与分析", "执行中");
      try {
        const data = await runWithLiveProgress(
          currentRunId,
          workingBody,
          "/api/resume_async",
          { run_id: currentRunId, resume: payload },
          "正在检索官网规格、实测数据与真实用户评价…"
        );
        workingBody.closest(".msg-row").remove();
        await refreshSidebarCounts();
        await handleStepResponse(data);
      } catch (err) {
        workingBody.closest(".msg-row").remove();
        renderErrorBubble("调研或撰稿阶段出错", err && err.message ? err.message : String(err));
      }
    }

    async function handleStepResponse(data) {
      pendingInterrupt = data.interrupt || null;

      if (data.status === "chat_reply") {
        closeClarifyDrawer();
        renderChatReplyBubble(data);
        return;
      }

      if (data.status === "completed") {
        closeClarifyDrawer();
        if (data.report_status === "plan_rejected") {
          setStepperStage("plan");
          setStatus("计划已取消", "warn");
          const body = createAiBubble("已取消当前研究计划", "已终止");
          body.innerHTML = `
            <div class="sub-muted" style="line-height:1.6;">
              已停止本次研究任务，未启动网页抓取与报告导出。您可以在下方输入框重新描述需求，或调整机型后再发起调研。
            </div>
            <div style="display:flex;justify-content:flex-end;margin-top:12px;">
              <button type="button" class="btn btn-primary" id="chat-restart-hero-btn">重新发起调研</button>
            </div>
          `;
          body.querySelector("#chat-restart-hero-btn").onclick = () => {
            switchView("new");
            document.getElementById("raw-request").focus();
          };
          scrollChatBottom();
          return;
        }
        activeCompletedRunId = currentRunId;
        syncFollowInputPlaceholder();
        setStepperStage("review");
        setStatus("执行完成 · 已发布", "ok");
        await renderDeliverableBubble(data, false);
        return;
      }

      const intr = data.interrupt || {};
      if (intr.type === "incremental_plan_approval") {
        setStepperStage("plan");
        setStatus("需确认增补对照机型 · 等待批准", "warn");
        const newSkus = Array.isArray(intr.new_skus) ? intr.new_skus : [];
        const allSkus = Array.isArray(intr.merged_skus) ? intr.merged_skus : [];
        const body = createAiBubble("确认增补对比机型研究计划", "等待批准");
        body.innerHTML = `
          <div style="font-size:13px;color:var(--ink-2);line-height:1.7;margin-bottom:10px;">
            ${escapeHtml(intr.reason || "检测到您希望新增对照机型，请确认是否启动补充检索与报告更新：")}
          </div>
          <div style="padding:10px 12px;border-radius:8px;background:var(--surface-soft);border:1px solid var(--border);font-size:12px;margin-bottom:10px;">
            <div><strong>拟新增机型：</strong>${escapeHtml(newSkus.join("、") || "待补充")}</div>
            <div style="margin-top:4px;color:var(--muted);"><strong>合并后对比列表：</strong>${escapeHtml(allSkus.join("、") || "—")}</div>
          </div>
          <div style="display:flex;justify-content:flex-end;gap:10px;">
            <button type="button" class="btn" id="inc-cancel-btn">仅保留当前报告</button>
            <button type="button" class="btn btn-primary" id="inc-approve-btn">批准增补并更新报告 →</button>
          </div>
        `;
        scrollChatBottom();
        const lockInc = () => {
          body.querySelector("#inc-cancel-btn").disabled = true;
          body.querySelector("#inc-approve-btn").disabled = true;
        };
        body.querySelector("#inc-cancel-btn").onclick = () => {
          lockInc();
          setStatus("已取消增补 · 保留当前报告", "ok");
          const note = createAiBubble("已取消增补调研", "未改动");
          note.innerHTML = `<div class="sub-muted">已为您保留当前版本报告，未发起额外网页检索。</div>`;
        };
        body.querySelector("#inc-approve-btn").onclick = () => {
          lockInc();
          sendFollowUp(intr.message || `补充对比 ${newSkus.join("、")}`);
        };
      } else if (intr.type === "intent_clarification") {
        setStepperStage("new");
        setStatus("请从下方弹窗补充偏好", "warn");
        openClarifyDrawer(intr.questions || [], intr.message || "");
      } else if (intr.type === "plan_approval") {
        setStepperStage("plan");
        setStatus("已识别场景 · 等待批准计划", "warn");
        const plan = intr.plan || {};
        const briefObj = intr.brief || {};
        const scenRaw = intr.scenario || briefObj.scenario || plan.scenario || "feature_launch";
        const scenZh = SCENARIO_ZH[scenRaw] || scenRaw;
        const body = createAiBubble(`已制定第 ${escapeHtml(plan.plan_version || 1)} 版研究计划`, `识别场景：${scenZh}`);
        const planSkuNames = (plan.candidate_skus || []).map((s) => String(s.sku_name || "").toLowerCase());
        const ourProd = String(briefObj.our_product || "").trim();
        const showConceptBanner = Boolean(ourProd && !planSkuNames.includes(ourProd.toLowerCase()));
        const conceptBannerHtml = showConceptBanner
          ? `<div style="margin-bottom:10px;padding:9px 12px;border-radius:8px;background:#EFF6FF;border:1px solid #BFDBFE;font-size:12px;color:#1E3A8A;line-height:1.6;"><strong>🎯 待推导新品目标：</strong>${escapeHtml(ourProd)}（本品参数无需预先输入，系统将采集下方对标竞品的真实参数与价格带分布，为您反推立项配置建议）</div>`
          : "";
        const skuRows = (plan.candidate_skus || []).map((s) => `
          <tr>
            <td><strong>${escapeHtml(s.sku_name)}</strong></td>
            <td>${escapeHtml(s.role || "对照样本")}</td>
            <td>${escapeHtml(s.selection_reason || s.rationale || "同价位核心对照样本")}</td>
          </tr>
        `).join("");
        const sqHtml = (plan.sub_questions || []).map((sq, idx) =>
          `<label class="codex-opt" style="margin-bottom:5px;">
            <input type="checkbox" name="chat_sq" value="${escapeHtml(sq.id)}" checked/>
            <span class="codex-opt-num">${idx + 1}</span>
            <span>${escapeHtml(sq.question)}</span>
          </label>`
        ).join("");
        body.innerHTML = `
          <div style="margin-bottom:10px;padding:9px 12px;border-radius:8px;background:var(--surface-soft);border:1px solid var(--border);font-size:12px;">
            <strong>改写后调研目标：</strong>${escapeHtml(intr.rewritten_prompt || "")}
          </div>
          ${conceptBannerHtml}
          <table class="plan-table">
            <thead><tr><th>候选机型</th><th>定位角色</th><th>入选依据</th></tr></thead>
            <tbody>${skuRows || '<tr><td colspan="3">待定</td></tr>'}</tbody>
          </table>
          <div class="codex-q-title" style="margin-top:8px;">比较维度与核查子问题</div>
          ${sqHtml}
          <div style="display:flex;justify-content:flex-end;gap:10px;margin-top:12px;">
            <button type="button" class="btn" id="chat-reject-plan">退回调整</button>
            <button type="button" class="btn btn-primary" id="chat-approve-plan">批准并开始调研 →</button>
          </div>
        `;
        scrollChatBottom();
        const lockPlanCard = () => {
          const rBtn = body.querySelector("#chat-reject-plan");
          const aBtn = body.querySelector("#chat-approve-plan");
          if (rBtn) rBtn.disabled = true;
          if (aBtn) aBtn.disabled = true;
        };
        body.querySelector("#chat-reject-plan").onclick = () => {
          openPlanAdjustDrawer(plan, lockPlanCard);
        };
        body.querySelector("#chat-approve-plan").onclick = () => {
          closeClarifyDrawer();
          lockPlanCard();
          const kept = Array.from(body.querySelectorAll('input[name="chat_sq"]:checked')).map((el) => el.value);
          resumeRun({ approved: true, keep_sub_question_ids: kept }, `批准研究计划（保留 ${kept.length} 个核查维度）并开始执行`);
        };
      } else if (intr.type === "human_review") {
        setStepperStage("review");
        setStatus("底稿与报告就绪 · 待终审", "warn");
        await renderDeliverableBubble(data, true);
      } else if (intr.type === "missing_data_resolution") {
        setStepperStage("exec");
        setStatus("已达 3 轮检索上限 · 请确认缺失参数", "warn");
        const missing = Array.isArray(intr.missing_items) ? intr.missing_items : [];
        const body = createAiBubble(
          `已完成 ${escapeHtml(intr.rounds_used || 3)} 轮自主检索，仍有关键参数未集齐`,
          "待补充或确认"
        );
        const rowsHtml = missing.map((m, idx) => `
          <tr>
            <td><strong>${escapeHtml(m.sku_name)}</strong></td>
            <td>${escapeHtml(m.label || m.field_name)}</td>
            <td style="font-size:12px;color:var(--muted);">${escapeHtml(m.reason || "")}</td>
            <td>
              <input type="text" class="comment-input" style="margin:0;" data-miss-idx="${idx}" placeholder="输入数值（可选，如 5999 / 5500 / 90 / 支持）"/>
            </td>
          </tr>
        `).join("");
        body.innerHTML = `
          <div class="warn-box" style="margin-bottom:10px;">
            ${escapeHtml(intr.message || "已达到 3 轮检索上限，以下必备字段在公开信源中仍有缺口：")}
          </div>
          ${renderAgentTraceCollapsible(intr.agent_trace || [])}
          <table class="plan-table">
            <thead><tr><th>机型</th><th>缺失参数</th><th>说明</th><th>手动补足数值</th></tr></thead>
            <tbody>${rowsHtml}</tbody>
          </table>
          <textarea id="missing-manual-note" class="codex-custom-input" rows="2" placeholder="或直接粘贴官网参数文字/补充说明（将自动记录为人工补足证据）…"></textarea>
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:12px;flex-wrap:wrap;">
            <button type="button" class="btn" id="miss-abort-btn" style="color:var(--red);border-color:var(--red-bd);">终止本次调研</button>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <button type="button" class="btn" id="miss-partial-btn">剔除缺失项，仅用已有数据生成</button>
              <button type="button" class="btn btn-primary" id="miss-submit-btn">提交补足数据并继续生成 →</button>
            </div>
          </div>
        `;
        scrollChatBottom();
        const lockBtns = () => {
          ["#miss-abort-btn", "#miss-partial-btn", "#miss-submit-btn"].forEach((sel) => {
            const b = body.querySelector(sel);
            if (b) b.disabled = true;
          });
        };
        body.querySelector("#miss-abort-btn").onclick = () => {
          lockBtns();
          resumeRun({ action: "abort" }, "终止本次调研（缺少核心参数）");
        };
        body.querySelector("#miss-partial-btn").onclick = () => {
          lockBtns();
          resumeRun({ action: "proceed_partial" }, "剔除缺失维度，仅基于已集齐数据生成报告");
        };
        body.querySelector("#miss-submit-btn").onclick = () => {
          const manualSpecs = [];
          missing.forEach((m, idx) => {
            const inp = body.querySelector(`[data-miss-idx="${idx}"]`);
            const val = inp ? inp.value.trim() : "";
            if (val) {
              manualSpecs.push({ sku_name: m.sku_name, field_name: m.field_name, value: val });
            }
          });
          const note = (body.querySelector("#missing-manual-note").value || "").trim();
          lockBtns();
          resumeRun(
            { action: "manual_supplement", manual_specs: manualSpecs, manual_note: note },
            `已手动补足 ${manualSpecs.length} 项数据，继续生成报告`
          );
        };
      }
    }

    function openPlanAdjustDrawer(plan, lockPlanCard) {
      const drawer = document.getElementById("clarify-drawer");
      if (!drawer) return;
      const skus = (plan.candidate_skus || []).map((s) => s.sku_name).filter(Boolean);

      const renderDrawer = () => {
        drawer.innerHTML = `
          <div class="clarify-card">
            <div class="clarify-progress-track">
              <div class="clarify-progress-fill" style="width:100%"></div>
            </div>
            <div class="clarify-hd">
              <div style="display:flex;align-items:center;gap:8px;">
                <span class="clarify-step-tag">调整研究计划 · Plan v${escapeHtml(plan.plan_version || 1)}</span>
                <span class="sub-muted">修改对标机型或补充调研要求后重新生成计划</span>
              </div>
              <button type="button" class="clarify-icon-btn" id="plan-adj-close" title="关闭">×</button>
            </div>
            <div style="padding:4px 16px 12px;">
              <div style="font-size:12px;font-weight:700;color:var(--ink-2);margin-bottom:6px;">当前对比机型</div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;" id="plan-adj-skus">
                ${skus.map((s, i) => `
                  <span style="display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;background:var(--surface-soft);border:1px solid var(--border);font-size:12px;">
                    <span>${escapeHtml(s)}</span>
                    <button type="button" data-rm-idx="${i}" style="border:0;background:transparent;color:var(--muted);padding:0 2px;">×</button>
                  </span>
                `).join("")}
              </div>
              <div style="display:flex;gap:8px;margin-bottom:10px;">
                <input type="text" id="plan-add-sku-inp" style="flex:1 1 auto;padding:6px 10px;border-radius:7px;border:1px solid var(--border-strong);font-size:12px;" placeholder="新增对照机型，如 Samsung Galaxy S24（回车添加）"/>
                <button type="button" class="btn" id="plan-add-sku-btn" style="padding:5px 12px;font-size:12px;">+ 添加机型</button>
              </div>
              <input type="text" id="plan-adjust-note" class="codex-custom-input" placeholder="补充调整意见（可选）：如改为侧重 6000mAh 电池与百瓦快充对比、换用新品立项视角…"/>
              <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-top:12px;">
                <button type="button" class="btn" id="plan-abort-btn" style="color:var(--red);border-color:var(--red-bd);">终止本次调研</button>
                <button type="button" class="btn btn-primary" id="plan-regen-btn">按调整重新生成计划 →</button>
              </div>
            </div>
          </div>
        `;
        drawer.classList.remove("hidden");

        drawer.querySelector("#plan-adj-close").onclick = () => closeClarifyDrawer();
        drawer.querySelectorAll("[data-rm-idx]").forEach((btn) => {
          btn.onclick = () => {
            skus.splice(Number(btn.getAttribute("data-rm-idx")), 1);
            renderDrawer();
          };
        });
        const addSku = () => {
          const val = (drawer.querySelector("#plan-add-sku-inp").value || "").trim();
          if (val && !skus.includes(val)) {
            skus.push(val);
            renderDrawer();
          }
        };
        drawer.querySelector("#plan-add-sku-btn").onclick = addSku;
        drawer.querySelector("#plan-add-sku-inp").addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            addSku();
          }
        });
        drawer.querySelector("#plan-abort-btn").onclick = () => {
          closeClarifyDrawer();
          if (lockPlanCard) lockPlanCard();
          resumeRun({ approved: false, reason: "用户取消了当前研究计划" }, "终止本次调研");
        };
        drawer.querySelector("#plan-regen-btn").onclick = async () => {
          const note = (drawer.querySelector("#plan-adjust-note").value || "").trim();
          const oldRunId = currentRunId;
          closeClarifyDrawer();
          if (lockPlanCard) lockPlanCard();
          if (oldRunId) {
            try {
              await fetch("/api/resume", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ run_id: oldRunId, resume: { approved: false, reason: "按用户意见重新规划" } })
              });
            } catch (_err) {
              // ignore old session cleanup error
            }
          }
          const parts = [];
          if (skus.length) parts.push(`对照机型限定为：${skus.join("、")}`);
          if (note) parts.push(`调整说明：${note}`);
          const base = (lastRawPrompt || "").trim();
          const revisedPrompt = parts.length ? `${base}（${parts.join("；")}）` : base;
          await startRun(revisedPrompt);
        };
      };
      renderDrawer();
    }

    async function renderDeliverableBubble(data, isPendingReview, includeTraceBubble = true) {
      let detail = null;
      try {
        const res = await fetch(`/api/runs/${encodeURIComponent(currentRunId)}/detail`);
        if (res.ok) detail = await res.json();
      } catch (_err) {
        detail = null;
      }
      const brief = (detail && detail.brief) || {};
      const scenZh = SCENARIO_ZH[brief.scenario] || brief.scenario || "竞品调研";
      const claims = (detail && detail.claims) || [];
      const evSources = (detail && detail.evidence_sources) || [];
      const gaps = (detail && detail.analysis_gaps) || [];
      const noEvidence = (detail && detail.report_status === "no_usable_evidence") || (evSources.length === 0 && claims.length === 0);
      const reportSec = (detail && detail.report_sections) || {};
      const writtenReport = (detail && detail.written_report) || reportSec.written_report || null;
      const agentTrace = (detail && detail.agent_trace) || reportSec.agent_trace || [];
      const execSummary = reportSec.executive_summary || "";
      const traceCollapsibleHtml = renderAgentTraceCollapsible(agentTrace);

      if (includeTraceBubble && traceCollapsibleHtml) {
        const traceBubble = createAiBubble("AI 思考过程与执行明细归档", "可追溯");
        traceBubble.innerHTML = traceCollapsibleHtml;
      }

      const formatInlineMd = (rawText) => {
        const cleaned = String(rawText || "")
          .replace(/\\[\\s*(?:src|claim|ws)_[a-zA-Z0-9_]+(?:\\s*[,，/、;\\s]+\\s*(?:src|claim|ws)_[a-zA-Z0-9_]+)*\\s*\\]/g, "")
          .replace(/\\b(?:src|claim|ws)_[a-zA-Z0-9_]+\\b/g, "");
        return escapeHtml(cleaned)
          .replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
      };

      const renderWrittenArticleHtml = (wr) => {
        if (!wr || !Array.isArray(wr.sections) || !wr.sections.length) return "";
        const tagsHtml = (wr.tags || []).map((t) =>
          `<span style="padding:2px 8px;border-radius:999px;background:#EFF6FF;color:#1D4ED8;font-size:11px;font-weight:600;border:1px solid #BFDBFE;">${escapeHtml(t)}</span>`
        ).join("");
        const tocList = (wr.toc && wr.toc.length ? wr.toc : wr.sections.map((s) => s.heading)).map((h) =>
          `<div style="font-size:12px;color:var(--cobalt);line-height:1.7;">${escapeHtml(h)}</div>`
        ).join("");
        const introParas = String(wr.introduction || "").split(/\\n\\n+/).filter((p) => p.trim()).map((p) =>
          `<p style="margin:0 0 10px;font-size:14px;line-height:1.8;color:var(--ink-2);">${formatInlineMd(p)}</p>`
        ).join("");
        const chaptersHtml = wr.sections.map((sec, idx) => {
          const subsHtml = (sec.subsections || []).map((sub) => {
            const pHtml = (sub.paragraphs || []).map((p) =>
              `<p style="margin:0 0 8px;font-size:14px;line-height:1.8;color:var(--ink-2);">${formatInlineMd(p)}</p>`
            ).join("");
            const bHtml = (sub.bullet_points || []).length
              ? `<ul style="margin:6px 0 10px;padding-left:18px;display:flex;flex-direction:column;gap:6px;">${sub.bullet_points.map((bp) => `<li style="font-size:13.5px;line-height:1.75;color:var(--ink-2);">${formatInlineMd(bp)}</li>`).join("")}</ul>`
              : "";
            return `
              <div style="margin-top:8px;">
                ${sub.subheading ? `<div style="font-size:13.5px;font-weight:700;color:var(--ink);margin-bottom:5px;">${escapeHtml(sub.subheading)}</div>` : ""}
                ${pHtml}
                ${bHtml}
              </div>
            `;
          }).join("");
          return `
            <div style="padding:12px 0;border-top:1px solid var(--border);">
              <h4 style="margin:0 0 8px;font-size:15px;font-weight:800;color:var(--ink);">${escapeHtml(sec.heading || ("章节 " + (idx + 1)))}</h4>
              ${sec.lead_paragraph ? `<p style="margin:0 0 8px;font-size:14px;line-height:1.8;color:var(--ink);">${formatInlineMd(sec.lead_paragraph)}</p>` : ""}
              ${subsHtml}
              ${sec.takeaway ? `<div style="margin-top:8px;padding:8px 11px;border-radius:7px;background:#EFF6FF;border-left:3px solid var(--cobalt);font-size:13px;color:#1E3A8A;line-height:1.65;"><strong>本章小结：</strong>${formatInlineMd(sec.takeaway)}</div>` : ""}
            </div>
          `;
        }).join("");
        const conclusionParas = String(wr.conclusion || "").split(/\\n\\n+/).filter((p) => p.trim()).map((p) =>
          `<p style="margin:0 0 8px;font-size:14px;line-height:1.8;color:var(--ink-2);">${formatInlineMd(p)}</p>`
        ).join("");
        return `
          <div style="margin:4px 0 12px;">
            <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:6px;">${tagsHtml}</div>
            <h3 style="margin:0 0 4px;font-size:17px;font-weight:800;color:var(--ink);line-height:1.4;">${escapeHtml(wr.title || "")}</h3>
            ${wr.subtitle ? `<div style="font-size:12px;color:var(--muted);margin-bottom:10px;">${escapeHtml(wr.subtitle)}</div>` : ""}
            ${tocList ? `<div style="padding:10px 12px;border-radius:8px;background:var(--surface-soft);border:1px solid var(--border);margin-bottom:12px;"><div style="font-size:12px;font-weight:700;color:var(--ink);margin-bottom:4px;">本文目录</div>${tocList}</div>` : ""}
            ${introParas ? `<div style="margin-bottom:10px;"><div style="font-size:14px;font-weight:800;color:var(--ink);margin-bottom:6px;">引言</div>${introParas}</div>` : ""}
            ${chaptersHtml}
            ${conclusionParas ? `<div style="padding-top:10px;border-top:1px solid var(--border);"><div style="font-size:15px;font-weight:800;color:var(--ink);margin-bottom:6px;">结语</div>${conclusionParas}</div>` : ""}
          </div>
        `;
      };

      const body = createAiBubble(
        noEvidence ? "未检索到可用权威信源（已阻止无依据生成）" : (isPendingReview ? "竞品分析完整报告已生成（待核准发布）" : "竞品分析完整报告已正式发布"),
        scenZh
      );
      const writtenArticleHtml = renderWrittenArticleHtml(writtenReport);
      const claimPreviewHtml = claims.slice(0, 3).map((c, idx) => `
        <div style="padding:7px 10px;border-radius:7px;background:var(--surface-soft);border:1px solid var(--border);font-size:12px;color:var(--ink);">
          <strong>${idx + 1}.</strong> ${escapeHtml(c.claim_text || c.statement || "")}
        </div>
      `).join("");
      body.innerHTML = noEvidence ? `
        <div class="warn-box">
          <strong>当前运行没有产出有效信源或结论：</strong><br/>
          ${gaps.length ? gaps.map((g) => `• ${escapeHtml(g)}`).join("<br/>") : "• 未匹配到权威信源。"}<br/>
        </div>
        ${execSummary ? `<div style="margin:10px 0;padding:10px 12px;border-radius:8px;background:var(--surface-soft);border:1px solid var(--border);font-size:13px;color:var(--ink-2);">${escapeHtml(execSummary)}</div>` : ""}
        <div class="bubble-cta-footer">
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <a class="btn" href="/runs/${encodeURIComponent(currentRunId)}/export/worksheets.xlsx" download>下载 Excel 底稿 (.xlsx)</a>
            <a class="btn" href="/runs/${encodeURIComponent(currentRunId)}/export/report.docx" download>下载 Word 报告 (.docx)</a>
          </div>
          <a class="btn btn-primary" href="/runs/${encodeURIComponent(currentRunId)}/workbench" target="_blank" rel="noopener noreferrer">查看完整报告 ↗</a>
        </div>
      ` : `
        ${writtenArticleHtml || (
          (execSummary ? `<div style="margin:0 0 10px;padding:10px 12px;border-radius:8px;background:var(--surface-tint);border:1px solid #BFDBFE;font-size:13px;color:var(--ink);font-weight:600;">${escapeHtml(execSummary)}</div>` : "")
          + (claimPreviewHtml ? `<div style="display:flex;flex-direction:column;gap:6px;margin-bottom:10px;">${claimPreviewHtml}</div>` : "")
        )}
        <div class="bubble-cta-footer">
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <a class="btn" href="/runs/${encodeURIComponent(currentRunId)}/export/worksheets.xlsx" download>下载 Excel 底稿 (.xlsx)</a>
            <a class="btn" href="/runs/${encodeURIComponent(currentRunId)}/export/report.docx" download>下载 Word 报告 (.docx)</a>
          </div>
          <a class="btn btn-primary" href="/runs/${encodeURIComponent(currentRunId)}/workbench" target="_blank" rel="noopener noreferrer">查看完整报告 ↗</a>
        </div>
      `;
      scrollChatBottom();
    }

    // ==================== VIEW 4: HISTORY REPORTS MASTER-DETAIL ====================
    async function loadHistoryReports() {
      const listEl = document.getElementById("history-list-scroll");
      try {
        const res = await fetch("/api/reports");
        historyReports = await res.json();
        document.getElementById("history-count-badge").textContent = String(historyReports.length || 0);
        renderHistoryList();
      } catch (_err) {
        listEl.innerHTML = `<div class="sub-muted" style="padding:12px;">读取历史报告失败。</div>`;
      }
    }

    function renderHistoryList() {
      const listEl = document.getElementById("history-list-scroll");
      const q = (document.getElementById("history-filter-input").value || "").trim().toLowerCase();
      const filtered = historyReports.filter((r) => {
        if (!q) return true;
        return [r.title, r.run_id, r.scenario, r.our_product].some((f) => String(f || "").toLowerCase().includes(q));
      });
      if (!filtered.length) {
        listEl.innerHTML = `<div class="sub-muted" style="padding:12px;">暂无符合条件的历史报告。</div>`;
        return;
      }
      if (!selectedHistoryRunId || !filtered.some((r) => r.run_id === selectedHistoryRunId)) {
        selectedHistoryRunId = filtered[0].run_id;
      }
      listEl.innerHTML = filtered.map((r) => `
        <button type="button" class="report-card ${r.run_id === selectedHistoryRunId ? "active" : ""}" data-hrid="${escapeHtml(r.run_id)}">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:4px;">
            <strong style="font-size:13px;color:var(--ink);">${escapeHtml(r.title || r.run_id)}</strong>
            <span class="status-pill ${r.status === "published" ? "ok" : "warn"}" style="padding:1px 7px;font-size:11px;">
              ${r.status === "published" ? "已发布" : "草稿"}
            </span>
          </div>
          <div class="mono sub-muted" style="font-size:11px;">${escapeHtml(r.run_id)} · v${escapeHtml(r.report_version)}</div>
          <div class="sub-muted tabular" style="font-size:11px;margin-top:4px;">
            ${escapeHtml(r.claims_count)} 条结论 · ${escapeHtml(r.evidence_count)} 条信源 · ${escapeHtml(r.updated_at || "")}
          </div>
        </button>
      `).join("");
      listEl.querySelectorAll(".report-card").forEach((btn) => {
        btn.onclick = () => selectHistoryReport(btn.getAttribute("data-hrid"));
      });
      selectHistoryReport(selectedHistoryRunId);
    }

    function selectHistoryReport(runId) {
      selectedHistoryRunId = runId;
      document.querySelectorAll("#history-list-scroll .report-card").forEach((c) => {
        c.classList.toggle("active", c.getAttribute("data-hrid") === runId);
      });
      const rec = historyReports.find((r) => r.run_id === runId);
      if (!rec) return;

      document.getElementById("history-preview-title").textContent = rec.title || rec.run_id;
      document.getElementById("history-preview-meta").textContent =
        `${rec.run_id} · Report v${rec.report_version} · ${rec.status === "published" ? "正式发布版" : "内部草稿版"}`;

      const enc = encodeURIComponent(runId);
      const wbUrl = `/runs/${enc}/workbench`;
      document.getElementById("history-preview-frame").src = wbUrl;

      const openChatBtn = document.getElementById("hist-open-chat");
      const dlXlsx = document.getElementById("hist-dl-xlsx");
      const dlDocx = document.getElementById("hist-dl-docx");
      const dlJson = document.getElementById("hist-dl-json");
      const openTab = document.getElementById("hist-open-tab");
      dlXlsx.href = `/runs/${enc}/export/worksheets.xlsx`;
      dlDocx.href = `/runs/${enc}/export/report.docx`;
      dlJson.href = `/runs/${enc}/export/report.json`;
      openTab.href = wbUrl;
      openChatBtn.onclick = () => openHistoryChat(runId);
      [openChatBtn, dlXlsx, dlDocx, dlJson, openTab].forEach((el) => el.classList.remove("hidden"));
    }

    async function openHistoryChat(runId) {
      currentRunId = runId;
      activeCompletedRunId = runId;
      document.getElementById("run-info").textContent = runId;
      document.getElementById("rail-active-run").textContent = `当前会话：${runId}`;
      syncFollowInputPlaceholder();
      document.getElementById("chat-stream").innerHTML = "";
      switchView("chat");
      setStepperStage("review");
      setStatus("已载入历史会话 · 可继续追问或改稿", "ok");
      try {
        const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/chat`);
        const hist = await res.json();
        const messages = Array.isArray(hist.messages) ? hist.messages : [];
        messages.forEach((msg) => {
          if (msg.role === "user") {
            appendUserBubble(msg.text || "");
          } else if (msg.role === "assistant") {
            const b = createAiBubble(msg.title || "AI 阶段响应", msg.badge || "");
            if (msg.kind === "error") {
              b.innerHTML = `<div class="error-box">${escapeHtml(msg.text || "")}</div>`;
            } else if (msg.kind === "advisor") {
              b.innerHTML = formatAdvisorMarkdown(msg.text || "");
            } else if (msg.kind === "plan" && msg.payload && msg.payload.plan) {
              const p = msg.payload.plan;
              const rows = (p.candidate_skus || []).map((s) =>
                `<tr><td><strong>${escapeHtml(s.sku_name)}</strong></td><td>${escapeHtml(s.role || "")}</td><td>${escapeHtml(s.selection_reason || "")}</td></tr>`
              ).join("");
              b.innerHTML = `<div style="font-size:12px;margin-bottom:8px;">${escapeHtml(msg.text || "")}</div><table class="plan-table"><thead><tr><th>候选机型</th><th>角色</th><th>说明</th></tr></thead><tbody>${rows}</tbody></table>`;
            } else {
              b.innerHTML = `<div style="font-size:13px;color:var(--ink-2);white-space:pre-wrap;">${escapeHtml(msg.text || "")}</div>`;
            }
          }
        });
        if (hist.agent_trace && hist.agent_trace.length) {
          const tb = createAiBubble("AI 执行轨迹与代码输出归档", "可追溯");
          tb.innerHTML = renderAgentTraceCollapsible(hist.agent_trace);
        }
        if (hist.written_report && hist.written_report.sections) {
          await renderDeliverableBubble({ report_status: hist.report_status || "complete" }, false, false);
        }
        scrollChatBottom();
      } catch (err) {
        renderErrorBubble("历史对话加载失败", String(err));
      }
    }

    async function sendFollowUp(message) {
      const targetRunId = activeCompletedRunId || currentRunId;
      if (!targetRunId) {
        await startRun(message);
        return;
      }
      appendUserBubble(message);
      setStepperStage("exec");
      setStatus("正在根据追问更新报告…", "active");
      const workingBody = createAiBubble("正在结合上下文调整分析报告", "更新中");

      try {
        const data = await runWithLiveProgress(
          targetRunId,
          workingBody,
          "/api/followup_async",
          { run_id: targetRunId, message: message, strict_llm: false },
          "正在结合历史对话与已收集数据修订分析报告…"
        );
        workingBody.closest(".msg-row").remove();
        currentRunId = data.run_id || targetRunId;
        activeCompletedRunId = currentRunId;
        syncFollowInputPlaceholder();
        setStepperStage("review");
        setStatus(`报告已更新至第 ${data.report_version || 2} 版`, "ok");
        await refreshSidebarCounts();
        await renderDeliverableBubble(data, false);
      } catch (err) {
        workingBody.closest(".msg-row").remove();
        renderErrorBubble("追问或报告修订失败", err && err.message ? err.message : String(err));
      }
    }

    // ==================== WIRE EVENTS & INIT ====================
    document.getElementById("rail-toggle-btn").addEventListener("click", () => document.body.classList.toggle("rail-collapsed"));
    document.querySelectorAll(".nav-btn").forEach((b) => {
      b.addEventListener("click", () => {
        const side = b.getAttribute("data-side");
        if (side === "new") {
          activeCompletedRunId = null;
          currentRunId = null;
          syncFollowInputPlaceholder();
        }
        switchView(side);
      });
    });
    document.getElementById("rail-back-to-chat").addEventListener("click", () => switchView("chat"));
    document.getElementById("refresh-history-btn").addEventListener("click", loadHistoryReports);
    document.getElementById("history-filter-input").addEventListener("input", renderHistoryList);

    const heroInpEl = document.getElementById("raw-request");
    heroInpEl.addEventListener("input", () => autoResizeComposer(heroInpEl));
    heroInpEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        startRun();
      }
    });
    const followInpEl = document.getElementById("chat-follow-input");
    followInpEl.addEventListener("input", () => autoResizeComposer(followInpEl));
    document.getElementById("chat-send-btn").addEventListener("click", () => {
      const val = followInpEl.value.trim();
      if (!val) return;
      followInpEl.value = "";
      autoResizeComposer(followInpEl);
      sendChatTurn(val, {});
    });
    followInpEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        document.getElementById("chat-send-btn").click();
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      if (e.key === "[") document.body.classList.toggle("rail-collapsed");
    });

    window.addEventListener("message", (event) => {
      const msg = event && event.data;
      if (!msg || msg.type !== "verispec:back_to_chat") return;
      const rid = msg.run_id ? String(msg.run_id) : "";
      if (rid && rid !== currentRunId) {
        openHistoryChat(rid);
      } else if (currentRunId) {
        switchView("chat");
      } else if (rid) {
        openHistoryChat(rid);
      } else {
        switchView("new");
      }
    });

    refreshSidebarCounts();
    const initRunId = new URLSearchParams(window.location.search).get("run_id");
    if (initRunId) {
      openHistoryChat(initRunId);
      if (window.history && window.history.replaceState) {
        window.history.replaceState({}, "", "/");
      }
    }
  </script>
</body>
</html>
"""


class WorkflowSessionManager:
    """Manages active LangGraph interactive sessions for the HTTP popup workbench."""

    def __init__(
        self,
        *,
        runs_root: str = "data/runs",
        env_backend: str = "local",
        llm_client: Optional[StructuredLLMClient] = None,
        searcher: Optional[AuthoritativeSourceSearcher] = None,
        fetcher: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.runs_root = runs_root
        self.env_backend = env_backend
        self.llm_client = llm_client or StructuredLLMClient()
        self.searcher = searcher or AuthoritativeSourceSearcher(llm_client=self.llm_client)
        self.fetcher = fetcher
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._jobs: Dict[str, Dict[str, Any]] = {}
        mem_db_path = Path(self.runs_root).resolve().parent / "long_term_memory.sqlite"
        self.memory_store = LangGraphMemoryStore(mem_db_path)
        self.protocol_adapter = LangGraphProtocolAdapter(
            runs_root=runs_root,
            env_backend=env_backend,
            llm_client=self.llm_client,
            searcher=self.searcher,
            fetcher=self.fetcher,
        )

    def _append_chat_event(
        self,
        env: LocalIsolatedEnv,
        *,
        role: str,
        kind: str,
        title: str,
        badge: str = "",
        text: str = "",
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        rel = "exports/chat_history.json"
        existing: List[Dict[str, Any]] = []
        try:
            raw = env.read_text(rel)
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                existing = parsed
        except Exception:
            existing = []
        existing.append(
            {
                "role": role,
                "kind": kind,
                "title": title,
                "badge": badge,
                "text": text,
                "payload": payload or {},
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        env.write_text(rel, json.dumps(existing, ensure_ascii=False, indent=2))

    def _record_state_to_chat(self, env: LocalIsolatedEnv, run_id: str, out: Dict[str, Any]) -> None:
        formatted = self._format_response(run_id, out)
        intr = formatted.get("interrupt") or {}
        if formatted.get("status") == "interrupted" and intr:
            itype = intr.get("type")
            if itype == "plan_approval":
                scen_code = str(
                    intr.get("scenario")
                    or (intr.get("brief") or {}).get("scenario")
                    or (intr.get("plan") or {}).get("scenario")
                    or ""
                )
                self._append_chat_event(
                    env,
                    role="assistant",
                    kind="plan",
                    title=f"已制定第 {intr.get('plan', {}).get('plan_version', 1)} 版研究计划",
                    badge=SCENARIO_LABELS.get(scen_code, scen_code),
                    text=str(intr.get("rewritten_prompt") or ""),
                    payload={
                        "plan": intr.get("plan") or {},
                        "brief": intr.get("brief") or {},
                        "scenario": scen_code,
                    },
                )
            elif itype == "missing_data_resolution":
                self._append_chat_event(
                    env,
                    role="assistant",
                    kind="missing_data",
                    title="达到 3 轮检索上限 · 存在未集齐参数",
                    badge="待选择",
                    text=str(intr.get("message") or ""),
                    payload={"missing_items": intr.get("missing_items") or []},
                )
        elif formatted.get("status") == "completed":
            wr = out.get("written_report") or (out.get("report_sections") or {}).get("written_report") or {}
            self._append_chat_event(
                env,
                role="assistant",
                kind="deliverable",
                title=str(wr.get("title") or "竞品分析报告已生成"),
                badge="已完成",
                text=str(wr.get("subtitle") or (out.get("report_sections") or {}).get("executive_summary") or ""),
                payload={"report_status": out.get("report_status")},
            )

    def _on_graph_progress(self, run_id: str, event: Dict[str, Any]) -> None:
        if not run_id or not isinstance(event, dict):
            return
        with self._lock:
            job = self._jobs.setdefault(
                run_id,
                {
                    "run_id": run_id,
                    "status": "running",
                    "seq": 0,
                    "phase_text": "",
                    "live_trace": [],
                    "result": None,
                    "error": None,
                },
            )
            job["seq"] = int(job.get("seq") or 0) + 1
            phase = str(event.get("phase_text") or "").strip()
            if phase:
                job["phase_text"] = phase
            trace_item = event.get("trace_item")
            if isinstance(trace_item, dict):
                sid = str(trace_item.get("step_id") or "").strip()
                if sid:
                    replaced = False
                    for idx, existing in enumerate(job["live_trace"]):
                        if isinstance(existing, dict) and str(existing.get("step_id") or "") == sid:
                            job["live_trace"][idx] = dict(trace_item)
                            replaced = True
                            break
                    if not replaced:
                        job["live_trace"].append(dict(trace_item))
                else:
                    job["live_trace"].append(dict(trace_item))

    def _sync_memory_preferences(self, out: Dict[str, Any]) -> None:
        """Persist confirmed product, market, scenario, and focus dimensions into LangGraph SqliteStore."""
        brief_raw = out.get("brief")
        plan_raw = out.get("plan")
        brief: Dict[str, Any] = brief_raw if isinstance(brief_raw, dict) else {}
        plan: Dict[str, Any] = plan_raw if isinstance(plan_raw, dict) else {}
        our_product = str(brief.get("our_product") or "").strip()
        target_market = str(brief.get("target_market") or "").strip()
        scenario = str(brief.get("scenario") or "").strip()
        if not (our_product or scenario or target_market):
            return
        cand_raw = plan.get("candidate_skus")
        cand_list = cand_raw if isinstance(cand_raw, list) else []
        cand_skus = [
            str(item.get("sku_name") or "").strip()
            for item in cand_list
            if isinstance(item, dict) and str(item.get("sku_name") or "").strip()
        ]
        focus_raw = brief.get("focus_metrics")
        focus_list = focus_raw if isinstance(focus_raw, list) else []
        focus_metrics = [
            str(m).strip() for m in focus_list if str(m).strip()
        ]
        self.memory_store.record_session_preferences(
            our_product=our_product,
            target_market=target_market,
            scenario=scenario,
            focus_metrics=focus_metrics,
            candidate_skus=cand_skus,
        )

    def _get_or_rehydrate_session(self, run_id: str) -> Dict[str, Any]:
        """Return live in-memory session or rehydrate from SqliteSaver + disk exports."""
        with self._lock:
            sess = self._sessions.get(run_id)
        if sess is not None:
            return sess

        run_dir = self._find_run_dir(run_id)
        if run_dir is None:
            raise KeyError(f"Unknown run_id: {run_id}")

        env = create_env_backend(run_id, runs_root=self.runs_root, env_backend=self.env_backend)
        saver, conn = create_sqlite_checkpointer(env)
        graph = build_specaudit_graph(
            checkpointer=saver,
            store=self.memory_store.store,
            fetcher=self.fetcher,
            llm_client=self.llm_client,
            searcher=self.searcher,
            progress_callback=self._on_graph_progress,
        )
        config = {"configurable": {"thread_id": run_id}}

        last_state: Dict[str, Any] = {
            "run_id": run_id,
            "runs_root": self.runs_root,
            "env_backend": self.env_backend,
        }
        try:
            snap = graph.get_state(config)
            if snap is not None and isinstance(getattr(snap, "values", None), dict) and snap.values:
                last_state.update(dict(snap.values))
                snap_tasks = getattr(snap, "tasks", None) or ()
                snap_interrupts = [
                    intr
                    for task in snap_tasks
                    for intr in (getattr(task, "interrupts", None) or ())
                ]
                if snap_interrupts and "__interrupt__" not in last_state:
                    last_state["__interrupt__"] = snap_interrupts
        except Exception:
            pass

        exports_dir = run_dir / "exports"
        pub_json = _pick_latest_export(exports_dir, ("published_report_v*.json",))
        draft_json = _pick_latest_export(exports_dir, ("draft_report_v*.json",))
        latest_json = pub_json or draft_json
        if latest_json is not None and latest_json.exists():
            try:
                meta = json.loads(latest_json.read_text(encoding="utf-8"))
                for key in (
                    "brief",
                    "plan",
                    "report_sections",
                    "written_report",
                    "agent_trace",
                    "report_status",
                    "analysis_gaps",
                    "plan_version",
                    "report_version",
                    "report_content_sha256",
                    "export_mode",
                ):
                    if key not in last_state or not last_state.get(key):
                        if meta.get(key) is not None:
                            last_state[key] = meta[key]
                if pub_json is not None:
                    last_state.setdefault("published_report_path", str(pub_json))
                if draft_json is not None:
                    last_state.setdefault("draft_report_path", str(draft_json))
            except Exception:
                pass
        for state_key, patterns in (
            ("published_workbench_path", ("published_workbench_v*.html",)),
            ("draft_workbench_path", ("draft_workbench_v*.html",)),
            ("published_docx_path", ("published_report_v*.docx",)),
            ("draft_docx_path", ("draft_report_v*.docx",)),
            ("published_xlsx_path", ("published_worksheets_v*.xlsx",)),
            ("draft_xlsx_path", ("draft_worksheets_v*.xlsx",)),
        ):
            picked = _pick_latest_export(exports_dir, patterns)
            if picked is not None and picked.exists() and not last_state.get(state_key):
                last_state[state_key] = str(picked)

        rehydrated = {
            "graph": graph,
            "config": config,
            "env": env,
            "conn": conn,
            "last_state": last_state,
        }
        with self._lock:
            existing = self._sessions.get(run_id)
            if existing is not None:
                try:
                    conn.close()
                except Exception:
                    pass
                return existing
            self._sessions[run_id] = rehydrated
        return rehydrated

    def start_run(
        self,
        raw_request: str,
        *,
        brief_overrides: Optional[Dict[str, Any]] = None,
        candidate_skus_hint: Optional[List[str]] = None,
        initial_plan_version: int = 1,
        reset_checkpoint: bool = False,
        auto_publish: bool = False,
        strict_llm: bool = False,
        run_id: Optional[str] = None,
        chat_display_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        run_id = run_id or f"ui_{uuid.uuid4().hex[:8]}"
        env = create_env_backend(run_id, runs_root=self.runs_root, env_backend=self.env_backend)
        saver, conn = create_sqlite_checkpointer(env)
        if reset_checkpoint and hasattr(saver, "delete_thread"):
            try:
                saver.delete_thread(run_id)
            except Exception:
                pass
        graph = build_specaudit_graph(
            checkpointer=saver,
            store=self.memory_store.store,
            fetcher=self.fetcher,
            llm_client=self.llm_client,
            searcher=self.searcher,
            progress_callback=self._on_graph_progress,
        )
        config = {"configurable": {"thread_id": run_id}}
        memory_hint = self.memory_store.format_prompt_hint()
        initial_state: Dict[str, Any] = {
            "run_id": run_id,
            "runs_root": self.runs_root,
            "env_backend": self.env_backend,
            "raw_request": raw_request,
            "plan_version": max(1, int(initial_plan_version)),
            "memory_hint": memory_hint,
            "auto_publish_report": bool(auto_publish),
            "strict_llm": bool(strict_llm),
            "max_supplementation_rounds": 3,
        }
        if candidate_skus_hint:
            initial_state["candidate_skus_hint"] = [str(s) for s in candidate_skus_hint if str(s).strip()]
        if brief_overrides:
            initial_state["brief"] = dict(brief_overrides)

        display_txt = raw_request if chat_display_text is None else chat_display_text
        self._append_chat_event(env, role="user", kind="prompt", title="用户提问", text=display_txt)
        try:
            out = graph.invoke(initial_state, config=config)
        except Exception as exc:
            self._append_chat_event(
                env,
                role="assistant",
                kind="error",
                title="执行失败",
                badge="错误",
                text=f"{type(exc).__name__}: {exc}",
            )
            conn.close()
            raise

        with self._lock:
            self._sessions[run_id] = {
                "graph": graph,
                "config": config,
                "env": env,
                "conn": conn,
                "last_state": out,
            }
        self._sync_memory_preferences(out)
        self._record_state_to_chat(env, run_id, out)
        return self._format_response(run_id, out)

    def resume_run(self, run_id: str, resume_payload: Any) -> Dict[str, Any]:
        sess = self._get_or_rehydrate_session(run_id)
        env = sess["env"]
        if isinstance(resume_payload, dict):
            if resume_payload.get("approved") is True:
                self._append_chat_event(env, role="user", kind="action", title="计划批准", text="批准研究计划并开始自主检索与核算")
            elif resume_payload.get("approved") is False:
                self._append_chat_event(env, role="user", kind="action", title="取消计划", text=str(resume_payload.get("reason") or "拒绝研究计划"))
            elif resume_payload.get("action"):
                self._append_chat_event(
                    env,
                    role="user",
                    kind="action",
                    title="缺失参数处置",
                    text=f"用户选择：{resume_payload.get('action')}",
                    payload=resume_payload,
                )
        try:
            out = sess["graph"].invoke(Command(resume=resume_payload), config=sess["config"])
        except Exception as exc:
            self._append_chat_event(
                env,
                role="assistant",
                kind="error",
                title="执行失败",
                badge="错误",
                text=f"{type(exc).__name__}: {exc}",
            )
            raise
        sess["last_state"] = out
        self._sync_memory_preferences(out)
        self._record_state_to_chat(env, run_id, out)
        return self._format_response(run_id, out)

    def handle_chat_turn(
        self,
        message: str,
        *,
        run_id: Optional[str] = None,
        force_action: Optional[str] = None,
        plan_seed: Optional[Dict[str, Any]] = None,
        strict_llm: bool = False,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Route user message between free exploration/Q&A, gated plan proposal, and direct report edit."""
        clean_msg = str(message or "").strip()
        if not clean_msg:
            raise ValueError("输入内容不能为空。")

        is_existing = bool(
            run_id
            and (
                (run_id in self._sessions)
                or (self._find_run_dir(run_id) is not None)
            )
        )
        if is_existing and run_id is not None:
            sess = self._get_or_rehydrate_session(run_id)
            env = sess["env"]
            state = dict(sess["last_state"])
            db = RunDatabase(env)
            chat_history = self.get_chat_history(run_id).get("messages", [])
        else:
            run_id = run_id or f"ui_{uuid.uuid4().hex[:8]}"
            env = create_env_backend(run_id, runs_root=self.runs_root, env_backend=self.env_backend)
            db = RunDatabase(env)
            state = {
                "run_id": run_id,
                "runs_root": self.runs_root,
                "env_backend": self.env_backend,
            }
            saver, conn = create_sqlite_checkpointer(env)
            graph = build_specaudit_graph(
                checkpointer=saver,
                store=self.memory_store.store,
                fetcher=self.fetcher,
                llm_client=self.llm_client,
                searcher=self.searcher,
                progress_callback=self._on_graph_progress,
            )
            with self._lock:
                self._sessions[run_id] = {
                    "graph": graph,
                    "config": {"configurable": {"thread_id": run_id}},
                    "env": env,
                    "conn": conn,
                    "last_state": state,
                }
            chat_history = []

        has_existing_report = bool(
            state.get("written_report")
            or (
                isinstance(state.get("report_sections"), dict)
                and state["report_sections"].get("written_report")
            )
            or state.get("published_report_path")
            or state.get("draft_report_path")
        )
        plan_raw = state.get("plan")
        plan_dict: Dict[str, Any] = plan_raw if isinstance(plan_raw, dict) else {}
        existing_skus = [
            str(s.get("sku_name") or "").strip()
            for s in (plan_dict.get("candidate_skus") or [])
            if isinstance(s, dict) and str(s.get("sku_name") or "").strip()
        ]
        formatted_curr = self._format_response(run_id, state) if is_existing else {}
        curr_intr = formatted_curr.get("interrupt") if formatted_curr.get("status") == "interrupted" else None
        curr_intr_type = str((curr_intr or {}).get("type") or "")

        if (
            curr_intr_type == "missing_data_resolution"
            and force_action is None
            and not clean_msg.endswith(("?", "？", "吗", "呢"))
            and any(
                tok in clean_msg
                for tok in (
                    "无法确定",
                    "没有参数",
                    "不知道参数",
                    "探索新品",
                    "探索参数",
                    "确定新品的参数",
                    "反推",
                    "跳过",
                    "不用补",
                    "直接生成",
                    "已有数据",
                    "现有数据",
                    "继续生成",
                    "直接出报告",
                )
            )
        ):
            updated_brief = dict(state.get("brief") or {})
            if any(tok in clean_msg for tok in ("目的", "确定新品", "探索新品", "反推")):
                updated_brief["core_decision"] = clean_msg
                updated_brief["scenario"] = "new_product_pitch"
            self._append_chat_event(env, role="user", kind="prompt", title="用户补充说明", text=clean_msg)
            return self.resume_run(run_id, {"action": "proceed_partial", "updated_brief": updated_brief})

        if force_action == "chat_or_explore":
            decision = RouterDecision(action="chat_or_explore", reason="用户选择自由交流")
        elif force_action == "propose_plan":
            decision = RouterDecision(action="propose_plan", reason="用户确认基于当前方向制定研究计划")
        elif force_action == "revise_report":
            decision = RouterDecision(action="revise_report", reason="用户确认将讨论结论更新进报告")
        else:
            if progress_cb is not None:
                progress_cb({"phase_text": "正在判断问题意图与交互方式…"})
            decision = classify_turn_intent(
                clean_msg,
                has_existing_report=has_existing_report,
                existing_skus=existing_skus,
                chat_history=chat_history,
                llm_client=self.llm_client,
            )

        if decision.action == "chat_or_explore":
            self._append_chat_event(env, role="user", kind="prompt", title="用户提问", text=clean_msg)
            memory_hint = self.memory_store.format_prompt_hint()
            if progress_cb is not None:
                progress_cb(
                    {
                        "phase_text": (
                            "正在检索参考信息并组织研究顾问回复…"
                            if decision.needs_quick_search
                            else "AI 正在思考并组织回复…"
                        )
                    }
                )

            last_r_live = ""
            r_done_emitted = False

            def _on_adv_delta(delta: Dict[str, Any]) -> None:
                nonlocal last_r_live, r_done_emitted
                if progress_cb is None:
                    return
                r_live = str(delta.get("reasoning_content") or "").strip()
                c_live = str(delta.get("content") or "").strip()
                if r_live:
                    last_r_live = r_live
                if r_live and not c_live:
                    progress_cb(
                        {
                            "phase_text": "研究顾问正在思考分析…",
                            "trace_item": {
                                "step_id": "advisor_live_cot",
                                "round": 0,
                                "step_type": "reasoning",
                                "status": "running",
                                "title": "研究顾问 · 思考推演",
                                "reasoning_content": r_live,
                                "tool_name": "",
                                "tool_args": {},
                                "code": "",
                                "command": "",
                                "stdout": "",
                                "stderr": "",
                                "exit_code": None,
                                "duration_ms": 0,
                                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            },
                        }
                    )
                    return
                if c_live:
                    payload: Dict[str, Any] = {"phase_text": "正在整理研究顾问回复…"}
                    if last_r_live and not r_done_emitted:
                        r_done_emitted = True
                        payload["trace_item"] = {
                            "step_id": "advisor_live_cot",
                            "round": 0,
                            "step_type": "reasoning",
                            "status": "success",
                            "title": "研究顾问 · 思考推演",
                            "reasoning_content": last_r_live,
                            "tool_name": "",
                            "tool_args": {},
                            "code": "",
                            "command": "",
                            "stdout": "",
                            "stderr": "",
                            "exit_code": 0,
                            "duration_ms": 0,
                            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    progress_cb(payload)

            with llm_stream_context(_on_adv_delta if progress_cb is not None else None):
                adv = run_advisor_turn(
                    clean_msg,
                    decision=decision,
                    has_existing_report=has_existing_report,
                    state=state,
                    db=db,
                    chat_history=chat_history,
                    memory_hint=memory_hint,
                    llm_client=self.llm_client,
                    searcher=self.searcher,
                )
            if progress_cb is not None and last_r_live and not r_done_emitted:
                progress_cb(
                    {
                        "phase_text": "正在整理研究顾问回复…",
                        "trace_item": {
                            "step_id": "advisor_live_cot",
                            "round": 0,
                            "step_type": "reasoning",
                            "status": "success",
                            "title": "研究顾问 · 思考推演",
                            "reasoning_content": last_r_live,
                            "tool_name": "",
                            "tool_args": {},
                            "code": "",
                            "command": "",
                            "stdout": "",
                            "stderr": "",
                            "exit_code": 0,
                            "duration_ms": 0,
                            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                    }
                )

            self._append_chat_event(
                env,
                role="assistant",
                kind="advisor",
                title="研究顾问",
                badge="问答探讨" if has_existing_report else "自由探索",
                text=adv.reply,
                payload={
                    "suggested_plan": adv.suggested_plan,
                    "can_apply_to_report": has_existing_report,
                },
            )
            return {
                "run_id": run_id,
                "status": "chat_reply",
                "reply": adv.reply,
                "suggested_plan": adv.suggested_plan,
                "can_apply_to_report": has_existing_report,
                "search_hits": adv.search_hits,
                "routing_reason": decision.reason,
            }

        if decision.action == "propose_plan" and not has_existing_report:
            prior_prompts = [
                str(m.get("text") or "").strip()
                for m in chat_history
                if m.get("role") == "user" and str(m.get("text") or "").strip()
            ]
            combined_req = (
                f"【前期对话背景】{'；'.join(prior_prompts[-3:])}\n【最新确认调研目标（最高优先级，以此为准）】{clean_msg}"
                if prior_prompts
                else clean_msg
            )
            preserved_skus = [
                s
                for s in existing_skus
                if not is_hypothetical_concept_sku(
                    s,
                    scenario="new_product_pitch",
                    context_text=clean_msg,
                )
            ]
            with self._lock:
                old_sess = self._sessions.pop(run_id, None)
            if old_sess is not None:
                try:
                    old_sess["conn"].close()
                except Exception:
                    pass
            for rel_ckpt in ("db/checkpoints.sqlite", "db/checkpoints.sqlite-wal", "db/checkpoints.sqlite-shm"):
                ckpt_p = env.workspace_root / rel_ckpt
                if ckpt_p.exists():
                    try:
                        ckpt_p.unlink()
                    except Exception:
                        pass
            next_plan_version = int(state.get("plan_version") or 1) + 1 if is_existing else 1
            return self.start_run(
                combined_req,
                brief_overrides=plan_seed,
                candidate_skus_hint=preserved_skus or None,
                initial_plan_version=next_plan_version,
                reset_checkpoint=is_existing,
                auto_publish=True,
                strict_llm=strict_llm,
                run_id=run_id,
                chat_display_text=clean_msg,
            )

        if decision.action == "propose_plan" and has_existing_report:
            existing_lower = {s.lower() for s in existing_skus}
            new_models = [m for m in _extract_models(clean_msg) if m.lower() not in existing_lower]
            merged_skus = list(existing_skus) + new_models
            self._append_chat_event(env, role="user", kind="followup", title="追问与补充请求", text=clean_msg)
            self._append_chat_event(
                env,
                role="assistant",
                kind="incremental_plan",
                title="确认增补对比机型研究计划",
                badge="等待批准",
                text=decision.reason or f"拟增补对比机型：{', '.join(new_models)}",
                payload={"existing_skus": existing_skus, "new_skus": new_models, "merged_skus": merged_skus},
            )
            return {
                "run_id": run_id,
                "status": "interrupted",
                "interrupt": {
                    "type": "incremental_plan_approval",
                    "message": clean_msg,
                    "existing_skus": existing_skus,
                    "new_skus": new_models,
                    "merged_skus": merged_skus,
                    "reason": decision.reason,
                },
            }

        # decision.action == "revise_report" (and has_existing_report is True)
        return self.follow_up_run(
            run_id,
            clean_msg,
            strict_llm=strict_llm,
            progress_cb=progress_cb,
        )

    def start_async_chat_turn(
        self,
        message: str,
        *,
        run_id: Optional[str] = None,
        force_action: Optional[str] = None,
        plan_seed: Optional[Dict[str, Any]] = None,
        strict_llm: bool = False,
    ) -> Dict[str, Any]:
        """Execute handle_chat_turn asynchronously and emit live CoT / status updates."""
        clean_msg = str(message or "").strip()
        if not clean_msg:
            raise ValueError("输入内容不能为空。")
        target_id = run_id or f"ui_{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._jobs[target_id] = {
                "run_id": target_id,
                "status": "running",
                "seq": 1,
                "phase_text": "正在理解您的提问并判断处理方式…",
                "live_trace": [],
                "result": None,
                "error": None,
            }

        def _worker() -> None:
            try:
                res = self.handle_chat_turn(
                    clean_msg,
                    run_id=target_id,
                    force_action=force_action,
                    plan_seed=plan_seed,
                    strict_llm=strict_llm,
                    progress_cb=lambda ev: self._on_graph_progress(target_id, ev),
                )
                with self._lock:
                    job = self._jobs[target_id]
                    job["seq"] = int(job.get("seq") or 0) + 1
                    job["status"] = "done"
                    job["phase_text"] = "已完成响应"
                    job["result"] = res
            except Exception as exc:
                with self._lock:
                    job = self._jobs[target_id]
                    job["seq"] = int(job.get("seq") or 0) + 1
                    job["status"] = "error"
                    job["error"] = f"{exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return {"run_id": target_id, "status": "running"}

    def start_async_run(
        self,
        raw_request: str,
        *,
        brief_overrides: Optional[Dict[str, Any]] = None,
        auto_publish: bool = False,
        strict_llm: bool = False,
    ) -> Dict[str, Any]:
        """Launch start_run asynchronously so intent/planning CoT streams live to the UI."""
        run_id = f"ui_{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._jobs[run_id] = {
                "run_id": run_id,
                "status": "running",
                "seq": 1,
                "phase_text": "正在解析调研目标、候选机型与适用业务场景…",
                "live_trace": [],
                "result": None,
                "error": None,
            }

        def _worker() -> None:
            try:
                res = self.start_run(
                    raw_request,
                    brief_overrides=brief_overrides,
                    auto_publish=auto_publish,
                    strict_llm=strict_llm,
                    run_id=run_id,
                )
                with self._lock:
                    job = self._jobs[run_id]
                    job["seq"] = int(job.get("seq") or 0) + 1
                    job["status"] = "done"
                    job["phase_text"] = "已完成意图解析与研究规划"
                    job["result"] = res
            except Exception as exc:
                with self._lock:
                    job = self._jobs[run_id]
                    job["seq"] = int(job.get("seq") or 0) + 1
                    job["status"] = "error"
                    job["error"] = f"{exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return {"run_id": run_id, "status": "running"}

    def start_async_resume(self, run_id: str, resume_payload: Any) -> Dict[str, Any]:
        """Launch resume_run in a background thread and track live progress."""
        sess = self._get_or_rehydrate_session(run_id)
        prior_trace: List[Dict[str, Any]] = []
        if isinstance(resume_payload, dict) and resume_payload.get("action"):
            raw_prior = sess["last_state"].get("agent_trace") or []
            if isinstance(raw_prior, list):
                prior_trace = [dict(item) for item in raw_prior if isinstance(item, dict)]
        with self._lock:
            self._jobs[run_id] = {
                "run_id": run_id,
                "status": "running",
                "seq": 1,
                "phase_text": "正在启动竞品检索与分析任务…",
                "live_trace": prior_trace,
                "result": None,
                "error": None,
            }

        def _worker() -> None:
            try:
                res = self.resume_run(run_id, resume_payload)
                with self._lock:
                    job = self._jobs[run_id]
                    job["seq"] = int(job.get("seq") or 0) + 1
                    job["status"] = "done"
                    job["phase_text"] = "已完成分析与报告生成"
                    job["result"] = res
            except Exception as exc:
                with self._lock:
                    job = self._jobs[run_id]
                    job["seq"] = int(job.get("seq") or 0) + 1
                    job["status"] = "error"
                    job["error"] = f"{exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return {"run_id": run_id, "status": "running"}

    def start_async_followup(
        self,
        run_id: str,
        message: str,
        *,
        strict_llm: bool = False,
    ) -> Dict[str, Any]:
        """Launch follow_up_run in a background thread and track live progress."""
        clean_msg = str(message or "").strip()
        if not clean_msg:
            raise ValueError("追问或修改指令不能为空。")
        self._get_or_rehydrate_session(run_id)
        with self._lock:
            self._jobs[run_id] = {
                "run_id": run_id,
                "status": "running",
                "seq": 1,
                "phase_text": "正在结合上下文与历史数据修订分析报告…",
                "live_trace": [],
                "result": None,
                "error": None,
            }

        def _worker() -> None:
            try:
                res = self.follow_up_run(
                    run_id,
                    clean_msg,
                    strict_llm=strict_llm,
                    progress_cb=lambda ev: self._on_graph_progress(run_id, ev),
                )
                with self._lock:
                    job = self._jobs[run_id]
                    job["seq"] = int(job.get("seq") or 0) + 1
                    job["status"] = "done"
                    job["phase_text"] = f"已更新至第 {res.get('report_version', 2)} 版报告"
                    job["result"] = res
            except Exception as exc:
                with self._lock:
                    job = self._jobs[run_id]
                    job["seq"] = int(job.get("seq") or 0) + 1
                    job["status"] = "error"
                    job["error"] = f"{exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return {"run_id": run_id, "status": "running"}

    def get_run_progress(self, run_id: str) -> Dict[str, Any]:
        """Return current background execution phase, live CoT/tool trace, and completion result."""
        with self._lock:
            job = self._jobs.get(run_id)
            if job is not None:
                return {
                    "run_id": run_id,
                    "status": job["status"],
                    "seq": int(job.get("seq") or 0),
                    "phase_text": job["phase_text"],
                    "live_trace": list(job["live_trace"]),
                    "result": job["result"],
                    "error": job["error"],
                }
            known_live = run_id in self._sessions
        if not known_live and self._find_run_dir(run_id) is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        return {
            "run_id": run_id,
            "status": "idle",
            "seq": 0,
            "phase_text": "",
            "live_trace": [],
            "result": None,
            "error": None,
        }

    def follow_up_run(
        self,
        run_id: str,
        message: str,
        *,
        strict_llm: bool = False,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Handle multi-turn follow-up prompts: either incremental research or targeted report revision."""
        clean_msg = str(message or "").strip()
        if not clean_msg:
            raise ValueError("追问或修改指令不能为空。")

        sess = self._get_or_rehydrate_session(run_id)
        env = sess["env"]
        state = dict(sess["last_state"])
        db = RunDatabase(env)

        self._append_chat_event(env, role="user", kind="followup", title="追问与修改要求", text=clean_msg)
        chat_history = self.get_chat_history(run_id).get("messages", [])

        brief_raw = dict(state.get("brief") or {})
        scenario_raw = str(brief_raw.get("scenario") or "feature_launch")
        if scenario_raw not in {"feature_launch", "new_product_pitch", "post_launch_review"}:
            scenario_raw = "feature_launch"
        brief_obj = ResearchBrief(
            brief_id=str(brief_raw.get("brief_id") or f"brief_{run_id}"),
            our_product=str(brief_raw.get("our_product") or "目标主力机型"),
            scenario=cast(ResearchScenario, scenario_raw),
            target_market=str(brief_raw.get("target_market") or "目标价位段市场"),
            target_users=str(brief_raw.get("target_users") or "主流换机用户"),
            core_decision=str(brief_raw.get("core_decision") or clean_msg),
            audience=str(brief_raw.get("audience") or "产品评审会（PM / MI）"),
            constraints=[str(x) for x in (brief_raw.get("constraints") or [])],
        )

        plan_raw = dict(state.get("plan") or {})
        existing_cand = list(plan_raw.get("candidate_skus") or [])
        existing_sku_names = [
            str(s.get("sku_name") or "").strip()
            for s in existing_cand
            if isinstance(s, dict) and str(s.get("sku_name") or "").strip()
        ]
        if not existing_sku_names:
            existing_sku_names = [brief_obj.our_product]
            existing_cand = assign_scenario_candidate_skus(
                brief_obj.scenario, existing_sku_names, brief_obj.our_product
            )

        mentioned_models = _extract_models(clean_msg)
        existing_lower = {name.lower() for name in existing_sku_names}
        new_models = [m for m in mentioned_models if m.lower() not in existing_lower]

        agent_trace = list(state.get("agent_trace") or [])
        analysis_gaps = list(state.get("analysis_gaps") or [])
        mode = "rewrite_only"

        if new_models:
            mode = "incremental_research"
            merged_names = list(existing_sku_names) + new_models
            existing_cand = assign_scenario_candidate_skus(
                brief_obj.scenario, merged_names, brief_obj.our_product
            )
            plan_raw["candidate_skus"] = existing_cand
            if progress_cb is not None:
                progress_cb({"phase_text": f"正在补充检索 {', '.join(new_models)} 的参数与口碑数据…"})

        plan_obj = ResearchPlan(
            plan_version=int(plan_raw.get("plan_version") or state.get("plan_version") or 1),
            brief_id=str(plan_raw.get("brief_id") or brief_obj.brief_id),
            candidate_skus=existing_cand,
            sub_questions=list(plan_raw.get("sub_questions") or build_scenario_sub_questions(brief_obj.scenario)),
            approved=True,
        )

        if mode == "incremental_research":
            research_agent = AutonomousResearchAgent(
                llm_client=self.llm_client,
                searcher=self.searcher,
                fetcher=self.fetcher,
            )
            try:
                res = research_agent.run(
                    brief=brief_obj,
                    plan=plan_obj,
                    env=env,
                    db=db,
                    max_rounds=2,
                    strict_llm=strict_llm,
                )
                if res.agent_trace:
                    agent_trace.extend(res.agent_trace)
            except Exception as exc:
                if strict_llm:
                    raise
                agent_trace.append(
                    {
                        "round": 0,
                        "step_type": "reasoning",
                        "title": "补充机型检索降级说明",
                        "reasoning_content": f"增量检索跳过或未完整命中：{exc}",
                        "tool_name": "",
                        "tool_args": {},
                        "code": "",
                        "command": "",
                        "stdout": "",
                        "stderr": "",
                        "exit_code": 0,
                        "duration_ms": 0,
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                )

        if progress_cb is not None:
            progress_cb({"phase_text": "正在结合历史会话上下文与新要求修订商业分析报告…"})

        claims = db.list_claims()
        recommendations = db.list_recommendations()
        raw_written = state.get("written_report") or (state.get("report_sections") or {}).get("written_report")
        if isinstance(raw_written, dict) and raw_written.get("sections"):
            existing_wr = WrittenReport.model_validate(raw_written)
        else:
            existing_wr = ReportWriterAgent(llm_client=None).write_report(
                brief=brief_obj,
                plan=plan_obj,
                env=env,
                db=db,
                claims=claims,
                recommendations=recommendations,
                analysis_gaps=analysis_gaps,
                export_mode=str(state.get("export_mode") or "internal_review"),
                report_status=str(state.get("report_status") or "complete"),
            )

        writer = ReportWriterAgent(llm_client=self.llm_client)

        last_followup_r = ""
        followup_r_done = False

        def _on_followup_delta(delta: Dict[str, Any]) -> None:
            nonlocal last_followup_r, followup_r_done
            if progress_cb is None:
                return
            r_live = str(delta.get("reasoning_content") or "").strip()
            c_live = str(delta.get("content") or "").strip()
            if r_live:
                last_followup_r = r_live
            if r_live and not c_live:
                progress_cb(
                    {
                        "phase_text": "正在思考修订策略…",
                        "trace_item": {
                            "step_id": "followup_writer_live_cot",
                            "round": 0,
                            "step_type": "reasoning",
                            "status": "running",
                            "title": "多轮追问改稿 · 思考推演",
                            "reasoning_content": r_live,
                            "tool_name": "",
                            "tool_args": {},
                            "code": "",
                            "command": "",
                            "stdout": "",
                            "stderr": "",
                            "exit_code": None,
                            "duration_ms": 0,
                            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                    }
                )
                return
            if c_live:
                headings = re.findall(r'"heading"\s*:\s*"([^"]+)"', c_live)
                phase_msg = (
                    f"正在修订章节：{headings[-1]}…"
                    if headings
                    else "正在整理修订后的报告章节…"
                )
                payload: Dict[str, Any] = {"phase_text": phase_msg}
                if last_followup_r and not followup_r_done:
                    followup_r_done = True
                    payload["trace_item"] = {
                        "step_id": "followup_writer_live_cot",
                        "round": 0,
                        "step_type": "reasoning",
                        "status": "success",
                        "title": "多轮追问改稿 · 思考推演",
                        "reasoning_content": last_followup_r,
                        "tool_name": "",
                        "tool_args": {},
                        "code": "",
                        "command": "",
                        "stdout": "",
                        "stderr": "",
                        "exit_code": 0,
                        "duration_ms": 0,
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                progress_cb(payload)

        with llm_stream_context(_on_followup_delta if progress_cb is not None else None):
            revised_wr = writer.revise_report(
                existing_report=existing_wr,
                user_instruction=clean_msg,
                chat_history=chat_history,
                brief=brief_obj,
                plan=plan_obj,
                env=env,
                db=db,
                claims=claims,
                recommendations=recommendations,
                analysis_gaps=analysis_gaps,
                strict_llm=strict_llm,
            )
        if progress_cb is not None and last_followup_r and not followup_r_done:
            progress_cb(
                {
                    "phase_text": "正在整理修订后的报告章节…",
                    "trace_item": {
                        "step_id": "followup_writer_live_cot",
                        "round": 0,
                        "step_type": "reasoning",
                        "status": "success",
                        "title": "多轮追问改稿 · 思考推演",
                        "reasoning_content": last_followup_r,
                        "tool_name": "",
                        "tool_args": {},
                        "code": "",
                        "command": "",
                        "stdout": "",
                        "stderr": "",
                        "exit_code": 0,
                        "duration_ms": 0,
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    },
                }
            )
        if writer.last_reasoning_content:
            agent_trace.append(
                {
                    "round": 0,
                    "step_type": "reasoning",
                    "title": "多轮追问改稿 · 思维链",
                    "reasoning_content": writer.last_reasoning_content,
                    "tool_name": "",
                    "tool_args": {},
                    "code": "",
                    "command": "",
                    "stdout": clean_msg,
                    "stderr": "",
                    "exit_code": 0,
                    "duration_ms": 0,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )

        new_version = int(state.get("report_version") or 1) + 1
        export_mode = str(state.get("export_mode") or "internal_review")
        report_status = str(state.get("report_status") or "complete")
        revised_dict = revised_wr.model_dump()

        pub_sections = build_report_sections(
            brief_obj,
            plan_obj,
            claims,
            recommendations,
            analysis_gaps,
            export_mode=export_mode,
            executive_summary=revised_wr.introduction,
        )
        pub_sections["written_report"] = revised_dict
        pub_sections["agent_trace"] = agent_trace

        content_sha = hashlib.sha256(
            json.dumps(
                {
                    "version": new_version,
                    "title": revised_wr.title,
                    "introduction": revised_wr.introduction,
                    "sections": revised_dict.get("sections"),
                    "conclusion": revised_wr.conclusion,
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        audit_trail = AuditTrailExport(
            run_id=run_id,
            plan_version=plan_obj.plan_version,
            report_version=new_version,
            report_content_sha256=content_sha,
            export_mode="external_demo" if export_mode == "external_demo" else "internal_review",
            reviewer_name="followup_session",
            reviewed_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            claim_decisions=[
                {"claim_id": c.claim_id, "human_review": c.verification.human_review} for c in claims
            ],
        )

        pub_payload = {
            "run_id": run_id,
            "plan_version": plan_obj.plan_version,
            "report_version": new_version,
            "report_content_sha256": content_sha,
            "export_mode": export_mode,
            "report_status": report_status,
            "analysis_gaps": analysis_gaps,
            "brief": brief_obj.model_dump(),
            "plan": plan_obj.model_dump(),
            "report_sections": pub_sections,
            "written_report": revised_dict,
            "agent_trace": agent_trace,
            "published_claims": [c.model_dump() for c in claims],
            "published_recommendations": [r.model_dump() for r in recommendations],
        }
        pub_path = env.write_text(
            f"exports/published_report_v{new_version}.json",
            json.dumps(pub_payload, ensure_ascii=False, indent=2),
        )
        pub_xlsx = export_worksheets_xlsx(
            env,
            db,
            output_rel_path=f"exports/published_worksheets_v{new_version}.xlsx",
            run_id=run_id,
            brief_dict=brief_obj.model_dump(),
            plan_dict=plan_obj.model_dump(),
            report_version=new_version,
            export_mode=export_mode,
            only_publishable=False,
        )
        pub_docx = export_report_docx(
            env,
            db,
            output_rel_path=f"exports/published_report_v{new_version}.docx",
            run_id=run_id,
            brief_dict=brief_obj.model_dump(),
            plan_dict=plan_obj.model_dump(),
            plan_version=plan_obj.plan_version,
            report_version=new_version,
            report_content_sha256=content_sha,
            export_mode=export_mode,
            analysis_gaps=analysis_gaps,
            only_publishable=False,
            written_report=revised_dict,
        )
        pub_wb = export_workbench_html(
            env,
            db,
            output_rel_path=f"exports/published_workbench_v{new_version}.html",
            run_id=run_id,
            brief_dict=brief_obj.model_dump(),
            plan_version=plan_obj.plan_version,
            report_version=new_version,
            report_content_sha256=content_sha,
            export_mode=export_mode,
            report_status=report_status,
            analysis_gaps=analysis_gaps,
            isolation_meta=dict(state.get("isolation_meta") or {"backend_kind": env.backend_kind}),
            rewritten_prompt=str(state.get("rewritten_prompt") or ""),
            audit_trail=audit_trail.model_dump(),
            report_sections=pub_sections,
            plan_dict=plan_obj.model_dump(),
            xlsx_path=pub_xlsx,
            docx_path=pub_docx,
            only_publishable=False,
        )

        state.update(
            {
                "brief": brief_obj.model_dump(),
                "plan": plan_obj.model_dump(),
                "plan_version": plan_obj.plan_version,
                "report_version": new_version,
                "report_content_sha256": content_sha,
                "written_report": revised_dict,
                "executive_summary": revised_wr.introduction,
                "report_sections": pub_sections,
                "agent_trace": agent_trace,
                "published_report_path": str(pub_path),
                "published_xlsx_path": str(pub_xlsx),
                "published_docx_path": str(pub_docx),
                "published_workbench_path": str(pub_wb),
            }
        )
        sess["last_state"] = state
        self._sync_memory_preferences(state)
        self._append_chat_event(
            env,
            role="assistant",
            kind="deliverable",
            title=f"{revised_wr.title}（第 {new_version} 版）",
            badge=f"v{new_version}",
            text=revised_wr.subtitle or revised_wr.introduction[:160],
            payload={"report_version": new_version, "mode": mode},
        )
        return {
            "run_id": run_id,
            "status": "completed",
            "mode": mode,
            "report_version": new_version,
            "report_status": report_status,
            "published_report_path": str(pub_path),
            "published_workbench_path": str(pub_wb),
        }

    def _find_run_dir(self, run_id: str) -> Optional[Path]:
        if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            return None
        root = Path(self.runs_root).resolve()
        candidate = (root / run_id).resolve()
        if candidate.parent != root or not candidate.is_dir():
            return None
        return candidate

    @staticmethod
    def _upgrade_workbench_html(html_text: str) -> str:
        """Ensure legacy exported workbench HTML renders vertical TOC and Back-to-Chat button."""
        out = html_text
        old_toc_css = (
            ".article-toc-links {\n"
            "      display: grid;\n"
            "      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));\n"
            "      gap: 6px 14px;\n"
            "    }"
        )
        new_toc_css = (
            ".article-toc-links {\n"
            "      display: flex;\n"
            "      flex-direction: column;\n"
            "      gap: 6px;\n"
            "    }"
        )
        if old_toc_css in out:
            out = out.replace(old_toc_css, new_toc_css, 1)
        elif ".article-toc-links" in out and "flex-direction: column" not in out and "</head>" in out:
            head, tail = out.rsplit("</head>", 1)
            out = f"{head}<style>.article-toc-links{{display:flex!important;flex-direction:column!important;gap:6px!important;}}</style></head>{tail}"
        if 'id="back-to-chat-btn"' not in out and '<button type="button" class="btn-outline" id="export-xlsx-btn">' in out and "</body>" in out:
            out = out.replace(
                '<button type="button" class="btn-outline" id="export-xlsx-btn">',
                '<button type="button" class="btn-outline" id="back-to-chat-btn">← 返回聊天</button>\n      <button type="button" class="btn-outline" id="export-xlsx-btn">',
                1,
            )
            back_script = (
                "<script>(function(){"
                "var b=document.getElementById('back-to-chat-btn');"
                "if(!b)return;"
                "b.addEventListener('click',function(){"
                "var rid='';try{var el=document.getElementById('specaudit-payload');"
                "if(el){rid=String((JSON.parse(el.textContent||'{}')).run_id||'');}}catch(e){}"
                "if(window.self!==window.top&&window.parent){"
                "window.parent.postMessage({type:'verispec:back_to_chat',run_id:rid},'*');return;}"
                "if(window.location.protocol==='http:'||window.location.protocol==='https:'){"
                "window.location.href=rid?'/?run_id='+encodeURIComponent(rid):'/';return;}"
                "if(window.history.length>1){window.history.back();}"
                "});})();</script></body>"
            )
            head, tail = out.rsplit("</body>", 1)
            out = f"{head}{back_script}{tail}"
        return out

    def get_workbench_html(self, run_id: str) -> str:
        with self._lock:
            sess = self._sessions.get(run_id)
        if sess is not None:
            state = sess["last_state"]
            for key in ("published_workbench_path", "draft_workbench_path"):
                p = state.get(key)
                if p and Path(p).exists():
                    return self._upgrade_workbench_html(Path(p).read_text(encoding="utf-8"))
            return "<html><body><p>工作台 HTML 尚未生成。</p></body></html>"
        run_dir = self._find_run_dir(run_id)
        if run_dir is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        picked = _pick_latest_export(
            run_dir / "exports",
            ("published_workbench_v*.html", "draft_workbench_v*.html"),
        )
        if picked is not None and picked.exists():
            return self._upgrade_workbench_html(picked.read_text(encoding="utf-8"))
        return "<html><body><p>工作台 HTML 尚未生成。</p></body></html>"

    def list_runs(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._sessions.items())
        summaries: List[Dict[str, Any]] = []
        for run_id, sess in items:
            state = sess["last_state"]
            env = sess["env"]
            db = RunDatabase(env)
            brief_raw = state.get("brief")
            brief: Dict[str, Any] = brief_raw if isinstance(brief_raw, dict) else {}
            formatted = self._format_response(run_id, state)
            intr_raw = formatted.get("interrupt")
            intr: Dict[str, Any] = intr_raw if isinstance(intr_raw, dict) else {}
            summaries.append(
                {
                    "run_id": run_id,
                    "status": formatted.get("status"),
                    "interrupt_type": intr.get("type"),
                    "report_status": state.get("report_status"),
                    "our_product": brief.get("our_product") or "",
                    "scenario": brief.get("scenario") or "",
                    "plan_version": int(state.get("plan_version") or 1),
                    "report_version": int(state.get("report_version") or 1),
                    "claims_count": len(db.list_claims()),
                    "evidence_count": len(db.list_evidence(exclude_internal=False)),
                }
            )
        return summaries

    def list_reports(self) -> List[Dict[str, Any]]:
        """List live and disk-persisted historical reports sorted newest-first."""
        records: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        with self._lock:
            live_items = list(self._sessions.items())

        for run_id, sess in live_items:
            seen_ids.add(run_id)
            state = sess["last_state"]
            env = sess["env"]
            exports_dir = env.resolve_path("exports")
            pub_json = state.get("published_report_path")
            draft_json = state.get("draft_report_path")
            if not pub_json and not draft_json:
                # Include session only once a draft/published report or claims exist, or show live run status.
                latest_json = _pick_latest_export(
                    exports_dir,
                    ("published_report_v*.json", "draft_report_v*.json"),
                )
            else:
                latest_json = Path(str(pub_json or draft_json))

            brief_raw = state.get("brief")
            brief: Dict[str, Any] = brief_raw if isinstance(brief_raw, dict) else {}
            our_product = str(brief.get("our_product") or "").strip()
            scenario = str(brief.get("scenario") or "").strip()
            scenario_label = SCENARIO_LABELS.get(scenario, scenario or "竞品调研")
            title = f"{our_product} · {scenario_label}" if our_product else run_id
            db = RunDatabase(env)
            claims_cnt = len(db.list_claims())
            ev_cnt = len(db.list_evidence(exclude_internal=False))
            formatted = self._format_response(run_id, state)
            is_pub = bool(pub_json and Path(str(pub_json)).exists()) or bool(
                _pick_latest_export(exports_dir, ("published_report_v*.json",))
            )
            has_draft = bool(draft_json and Path(str(draft_json)).exists()) or bool(
                _pick_latest_export(exports_dir, ("draft_report_v*.json",))
            )
            status = "published" if is_pub else ("draft" if has_draft else str(formatted.get("status") or "interrupted"))
            mtime = (
                latest_json.stat().st_mtime
                if latest_json is not None and latest_json.exists()
                else datetime.now(timezone.utc).timestamp()
            )
            updated_at = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            records.append(
                {
                    "run_id": run_id,
                    "title": title,
                    "our_product": our_product,
                    "scenario": scenario_label,
                    "status": status,
                    "report_version": int(state.get("report_version") or 1),
                    "plan_version": int(state.get("plan_version") or 1),
                    "claims_count": claims_cnt,
                    "evidence_count": ev_cnt,
                    "updated_at": updated_at,
                    "has_workbench": bool(
                        _pick_latest_export(
                            exports_dir,
                            ("published_workbench_v*.html", "draft_workbench_v*.html"),
                        )
                        or state.get("published_workbench_path")
                        or state.get("draft_workbench_path")
                    ),
                    "has_xlsx": bool(
                        _pick_latest_export(
                            exports_dir,
                            ("published_worksheets_v*.xlsx", "draft_worksheets_v*.xlsx"),
                        )
                        or state.get("published_xlsx_path")
                        or state.get("draft_xlsx_path")
                    ),
                    "has_docx": bool(
                        _pick_latest_export(
                            exports_dir,
                            ("published_report_v*.docx", "draft_report_v*.docx"),
                        )
                        or state.get("published_docx_path")
                        or state.get("draft_docx_path")
                    ),
                    "source": "live",
                }
            )

        root = Path(self.runs_root)
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if not child.is_dir() or child.name in seen_ids:
                    continue
                exports_dir = child / "exports"
                pub_json = _pick_latest_export(exports_dir, ("published_report_v*.json",))
                draft_json = _pick_latest_export(exports_dir, ("draft_report_v*.json",))
                latest_json = pub_json or draft_json
                if latest_json is None:
                    continue
                try:
                    payload = json.loads(latest_json.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(payload, dict):
                    continue
                brief_disk_raw = payload.get("brief")
                brief_d: Dict[str, Any] = brief_disk_raw if isinstance(brief_disk_raw, dict) else {}
                our_product = str(brief_d.get("our_product") or "").strip()
                scenario = str(brief_d.get("scenario") or "").strip()
                scenario_label = SCENARIO_LABELS.get(scenario, scenario or "竞品调研")
                title = f"{our_product} · {scenario_label}" if our_product else child.name
                claims_list = (
                    payload.get("published_claims")
                    if pub_json is not None
                    else payload.get("claims")
                )
                claims_cnt = len(claims_list) if isinstance(claims_list, list) else 0
                ev_reg_file = exports_dir / "evidence_registry.json"
                ev_cnt = 0
                if ev_reg_file.exists():
                    try:
                        ev_data = json.loads(ev_reg_file.read_text(encoding="utf-8"))
                        if isinstance(ev_data, list):
                            ev_cnt = len(ev_data)
                    except Exception:
                        ev_cnt = 0
                updated_at = datetime.fromtimestamp(
                    latest_json.stat().st_mtime, tz=timezone.utc
                ).strftime("%Y-%m-%d %H:%M")
                records.append(
                    {
                        "run_id": child.name,
                        "title": title,
                        "our_product": our_product,
                        "scenario": scenario_label,
                        "status": "published" if pub_json is not None else "draft",
                        "report_version": int(payload.get("report_version") or _extract_version_num(latest_json) or 1),
                        "plan_version": int(payload.get("plan_version") or 1),
                        "claims_count": claims_cnt,
                        "evidence_count": ev_cnt,
                        "updated_at": updated_at,
                        "has_workbench": _pick_latest_export(
                            exports_dir,
                            ("published_workbench_v*.html", "draft_workbench_v*.html"),
                        )
                        is not None,
                        "has_xlsx": _pick_latest_export(
                            exports_dir,
                            ("published_worksheets_v*.xlsx", "draft_worksheets_v*.xlsx"),
                        )
                        is not None,
                        "has_docx": _pick_latest_export(
                            exports_dir,
                            ("published_report_v*.docx", "draft_report_v*.docx"),
                        )
                        is not None,
                        "source": "disk",
                    }
                )

        records.sort(key=lambda item: (str(item.get("updated_at") or ""), str(item.get("run_id") or "")), reverse=True)
        return records

    def get_run_detail(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(run_id)
        if sess is not None:
            state = sess["last_state"]
            env = sess["env"]
            db = RunDatabase(env)
            ws_ids = list(state.get("worksheet_ids") or [])
            worksheets = [
                ws.model_dump()
                for wid in ws_ids
                if (ws := db.get_worksheet(wid)) is not None
            ]
            evidence_sources = [
                {
                    "evidence_id": rec.evidence_id,
                    "sku_name": rec.sku_name,
                    "source_type": rec.source_type,
                    "domain": urlparse(rec.original_url).netloc or rec.source_type,
                    "original_url": rec.original_url,
                    "captured_at": rec.captured_at,
                }
                for rec in db.list_evidence(exclude_internal=False)
            ]
            written_report = state.get("written_report") or (state.get("report_sections") or {}).get("written_report")
            agent_trace = state.get("agent_trace") or (state.get("report_sections") or {}).get("agent_trace") or []
            return {
                "run_id": run_id,
                "formatted": self._format_response(run_id, state),
                "brief": dict(state.get("brief") or {}),
                "plan": dict(state.get("plan") or {}),
                "report_sections": dict(state.get("report_sections") or {}),
                "written_report": written_report,
                "agent_trace": agent_trace,
                "report_status": state.get("report_status"),
                "analysis_gaps": list(state.get("analysis_gaps") or []),
                "plan_version": int(state.get("plan_version") or 1),
                "report_version": int(state.get("report_version") or 1),
                "claims": [c.model_dump() for c in db.list_claims()],
                "recommendations": [r.model_dump() for r in db.list_recommendations()],
                "worksheets": worksheets,
                "evidence_sources": evidence_sources,
                "draft_xlsx_path": state.get("draft_xlsx_path"),
                "draft_docx_path": state.get("draft_docx_path"),
                "published_xlsx_path": state.get("published_xlsx_path"),
                "published_docx_path": state.get("published_docx_path"),
            }

        # Fallback to persisted disk exports so historical reports can replay deliverables and traces!
        run_dir = self._find_run_dir(run_id)
        if run_dir is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        exports_dir = run_dir / "exports"
        latest_json = _pick_latest_export(exports_dir, ("published_report_v*.json", "draft_report_v*.json"))
        if latest_json is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        meta = json.loads(latest_json.read_text(encoding="utf-8"))
        env_disk = LocalIsolatedEnv(run_id=run_id, runs_root=self.runs_root)
        db_disk = RunDatabase(env_disk)
        evidence_sources = [
            {
                "evidence_id": rec.evidence_id,
                "sku_name": rec.sku_name,
                "source_type": rec.source_type,
                "domain": urlparse(rec.original_url).netloc or rec.source_type,
                "original_url": rec.original_url,
                "captured_at": rec.captured_at,
            }
            for rec in db_disk.list_evidence(exclude_internal=False)
        ]
        trace_file = exports_dir / "agent_trace.json"
        trace_disk = meta.get("agent_trace") or (meta.get("report_sections") or {}).get("agent_trace") or []
        if not trace_disk and trace_file.exists():
            try:
                trace_disk = json.loads(trace_file.read_text(encoding="utf-8"))
            except Exception:
                trace_disk = []
        return {
            "run_id": run_id,
            "brief": dict(meta.get("brief") or {}),
            "plan": dict(meta.get("plan") or {}),
            "report_sections": dict(meta.get("report_sections") or {}),
            "written_report": meta.get("written_report") or (meta.get("report_sections") or {}).get("written_report"),
            "agent_trace": trace_disk,
            "report_status": meta.get("report_status"),
            "analysis_gaps": list(meta.get("analysis_gaps") or []),
            "plan_version": int(meta.get("plan_version") or 1),
            "report_version": int(meta.get("report_version") or 1),
            "claims": meta.get("published_claims") or meta.get("claims") or [c.model_dump() for c in db_disk.list_claims()],
            "recommendations": meta.get("published_recommendations") or meta.get("recommendations") or [r.model_dump() for r in db_disk.list_recommendations()],
            "worksheets": meta.get("worksheets") or [],
            "evidence_sources": evidence_sources,
        }

    def get_chat_history(self, run_id: str) -> Dict[str, Any]:
        """Return persisted chat transcript + trace + written_report for live or disk runs."""
        with self._lock:
            sess = self._sessions.get(run_id)
        if sess is not None:
            env = sess["env"]
            state = sess["last_state"]
            chat_file = env.resolve_path("exports/chat_history.json")
            messages: List[Dict[str, Any]] = []
            if chat_file.exists():
                messages = json.loads(chat_file.read_text(encoding="utf-8"))
            return {
                "run_id": run_id,
                "messages": messages,
                "agent_trace": state.get("agent_trace") or (state.get("report_sections") or {}).get("agent_trace") or [],
                "written_report": state.get("written_report") or (state.get("report_sections") or {}).get("written_report"),
                "report_status": state.get("report_status") or "complete",
            }
        run_dir = self._find_run_dir(run_id)
        if run_dir is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        exports_dir = run_dir / "exports"
        chat_file = exports_dir / "chat_history.json"
        latest_json = _pick_latest_export(exports_dir, ("published_report_v*.json", "draft_report_v*.json"))
        meta = json.loads(latest_json.read_text(encoding="utf-8")) if latest_json and latest_json.exists() else {}
        messages = []
        if chat_file.exists():
            messages = json.loads(chat_file.read_text(encoding="utf-8"))
        elif meta:
            brief = meta.get("brief") or {}
            if brief.get("core_decision"):
                messages.append({"role": "user", "kind": "prompt", "text": str(brief.get("core_decision"))})
            if meta.get("plan"):
                messages.append(
                    {
                        "role": "assistant",
                        "kind": "plan",
                        "title": f"研究计划（Plan v{meta.get('plan_version', 1)}）",
                        "badge": str(brief.get("scenario") or ""),
                        "text": str(brief.get("core_decision") or ""),
                        "payload": {"plan": meta["plan"]},
                    }
                )
        trace_file = exports_dir / "agent_trace.json"
        trace_disk = meta.get("agent_trace") or (meta.get("report_sections") or {}).get("agent_trace") or []
        if not trace_disk and trace_file.exists():
            try:
                trace_disk = json.loads(trace_file.read_text(encoding="utf-8"))
            except Exception:
                trace_disk = []
        return {
            "run_id": run_id,
            "messages": messages,
            "agent_trace": trace_disk,
            "written_report": meta.get("written_report") or (meta.get("report_sections") or {}).get("written_report"),
            "report_status": meta.get("report_status") or "complete",
        }

    def export_xlsx_bytes(self, run_id: str) -> Tuple[str, bytes]:
        with self._lock:
            sess = self._sessions.get(run_id)
        if sess is not None:
            state = sess["last_state"]
            for key in ("published_xlsx_path", "draft_xlsx_path"):
                p = state.get(key)
                if p and Path(p).exists():
                    path_obj = Path(p)
                    return path_obj.name, path_obj.read_bytes()
            env = sess["env"]
            db = RunDatabase(env)
            export_mode = str(state.get("export_mode") or "internal_review")
            only_publishable = bool(state.get("published_report_path"))
            report_version = int(state.get("report_version") or 1)
            rel_path = f"exports/on_demand_worksheets_v{report_version}.xlsx"
            out_path = export_worksheets_xlsx(
                env,
                db,
                output_rel_path=rel_path,
                run_id=run_id,
                brief_dict=dict(state.get("brief") or {}),
                plan_dict=dict(state.get("plan") or {}),
                report_version=report_version,
                export_mode=export_mode,
                only_publishable=only_publishable,
            )
            state["draft_xlsx_path"] = str(out_path)
            return out_path.name, out_path.read_bytes()

        run_dir = self._find_run_dir(run_id)
        if run_dir is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        exports_dir = run_dir / "exports"
        existing = _pick_latest_export(
            exports_dir,
            ("published_worksheets_v*.xlsx", "draft_worksheets_v*.xlsx"),
        )
        if existing is not None and existing.exists():
            return existing.name, existing.read_bytes()
        pub_json = _pick_latest_export(exports_dir, ("published_report_v*.json",))
        draft_json = _pick_latest_export(exports_dir, ("draft_report_v*.json",))
        meta_file = pub_json or draft_json
        if meta_file is None:
            raise KeyError(f"No report exports for run_id: {run_id}")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        plan_dict = dict(meta.get("plan") or {})
        if not plan_dict and draft_json is not None and draft_json != meta_file:
            draft_meta = json.loads(draft_json.read_text(encoding="utf-8"))
            plan_dict = dict(draft_meta.get("plan") or {})
        env_disk = LocalIsolatedEnv(run_id=run_id, runs_root=self.runs_root)
        db_disk = RunDatabase(env_disk)
        report_version = int(meta.get("report_version") or 1)
        out_path = export_worksheets_xlsx(
            env_disk,
            db_disk,
            output_rel_path=f"exports/on_demand_worksheets_v{report_version}.xlsx",
            run_id=run_id,
            brief_dict=dict(meta.get("brief") or {}),
            plan_dict=plan_dict,
            report_version=report_version,
            export_mode=str(meta.get("export_mode") or "internal_review"),
            only_publishable=(pub_json is not None),
        )
        return out_path.name, out_path.read_bytes()

    def export_docx_bytes(self, run_id: str) -> Tuple[str, bytes]:
        with self._lock:
            sess = self._sessions.get(run_id)
        if sess is not None:
            state = sess["last_state"]
            for key in ("published_docx_path", "draft_docx_path"):
                p = state.get(key)
                if p and Path(p).exists():
                    path_obj = Path(p)
                    return path_obj.name, path_obj.read_bytes()
            env = sess["env"]
            db = RunDatabase(env)
            export_mode = str(state.get("export_mode") or "internal_review")
            only_publishable = bool(state.get("published_report_path"))
            plan_version = int(state.get("plan_version") or 1)
            report_version = int(state.get("report_version") or 1)
            rel_path = f"exports/on_demand_report_v{report_version}.docx"
            out_path = export_report_docx(
                env,
                db,
                output_rel_path=rel_path,
                run_id=run_id,
                brief_dict=dict(state.get("brief") or {}),
                plan_dict=dict(state.get("plan") or {}),
                plan_version=plan_version,
                report_version=report_version,
                report_content_sha256=str(state.get("report_content_sha256") or ""),
                export_mode=export_mode,
                analysis_gaps=list(state.get("analysis_gaps") or []),
                only_publishable=only_publishable,
                written_report=state.get("written_report") or (state.get("report_sections") or {}).get("written_report"),
            )
            state["draft_docx_path"] = str(out_path)
            return out_path.name, out_path.read_bytes()

        run_dir = self._find_run_dir(run_id)
        if run_dir is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        exports_dir = run_dir / "exports"
        existing = _pick_latest_export(
            exports_dir,
            ("published_report_v*.docx", "draft_report_v*.docx"),
        )
        if existing is not None and existing.exists():
            return existing.name, existing.read_bytes()
        pub_json = _pick_latest_export(exports_dir, ("published_report_v*.json",))
        draft_json = _pick_latest_export(exports_dir, ("draft_report_v*.json",))
        meta_file = pub_json or draft_json
        if meta_file is None:
            raise KeyError(f"No report exports for run_id: {run_id}")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        plan_dict = dict(meta.get("plan") or {})
        if not plan_dict and draft_json is not None and draft_json != meta_file:
            draft_meta = json.loads(draft_json.read_text(encoding="utf-8"))
            plan_dict = dict(draft_meta.get("plan") or {})
        env_disk = LocalIsolatedEnv(run_id=run_id, runs_root=self.runs_root)
        db_disk = RunDatabase(env_disk)
        report_version = int(meta.get("report_version") or 1)
        out_path = export_report_docx(
            env_disk,
            db_disk,
            output_rel_path=f"exports/on_demand_report_v{report_version}.docx",
            run_id=run_id,
            brief_dict=dict(meta.get("brief") or {}),
            plan_dict=plan_dict,
            plan_version=int(meta.get("plan_version") or 1),
            report_version=report_version,
            report_content_sha256=str(meta.get("report_content_sha256") or ""),
            export_mode=str(meta.get("export_mode") or "internal_review"),
            analysis_gaps=list(meta.get("analysis_gaps") or []),
            only_publishable=(pub_json is not None),
            written_report=meta.get("written_report") or (meta.get("report_sections") or {}).get("written_report"),
        )
        return out_path.name, out_path.read_bytes()

    def export_report_json_bytes(self, run_id: str) -> Tuple[str, bytes]:
        with self._lock:
            sess = self._sessions.get(run_id)
        if sess is not None:
            state = sess["last_state"]
            for key in ("published_report_path", "draft_report_path"):
                p = state.get(key)
                if p and Path(p).exists():
                    path_obj = Path(p)
                    return path_obj.name, path_obj.read_bytes()
        run_dir = self._find_run_dir(run_id)
        if run_dir is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        picked = _pick_latest_export(
            run_dir / "exports",
            ("published_report_v*.json", "draft_report_v*.json"),
        )
        if picked is not None and picked.exists():
            return picked.name, picked.read_bytes()
        raise KeyError(f"No JSON report found for run_id: {run_id}")

    def get_protocol_state(self, run_id: str) -> Dict[str, Any]:
        sess = self._get_or_rehydrate_session(run_id)
        out = sess["last_state"]
        formatted = self._format_response(run_id, out)
        formatted["report_version"] = out.get("report_version")
        formatted["report_content_sha256"] = out.get("report_content_sha256")
        formatted["publish_rejected_reason"] = out.get("publish_rejected_reason")
        return formatted

    def submit_audit_trail(self, run_id: str, audit_payload: Dict[str, Any]) -> Dict[str, Any]:
        decisions = {
            str(item["claim_id"]): {
                "status": str(item.get("human_review") or "pending"),
                "comment": str(item.get("reviewer_comment") or ""),
            }
            for item in audit_payload.get("claim_decisions", [])
            if isinstance(item, dict) and item.get("claim_id")
        }
        return self.resume_run(
            run_id,
            {
                "report_content_sha256": audit_payload.get("report_content_sha256"),
                "reviewer_name": audit_payload.get("reviewer_name") or "protocol_reviewer",
                "export_mode": audit_payload.get("export_mode") or "internal_review",
                "decisions": decisions,
            },
        )

    def close_all(self) -> None:
        self.protocol_adapter.close()
        self.memory_store.close()
        with self._lock:
            for sess in self._sessions.values():
                try:
                    sess["conn"].close()
                except Exception:
                    pass
            self._sessions.clear()

    @staticmethod
    def _format_response(run_id: str, out: Dict[str, Any]) -> Dict[str, Any]:
        interrupts = out.get("__interrupt__")
        if interrupts:
            first = interrupts[0]
            payload = first.value if hasattr(first, "value") else first
            return {"run_id": run_id, "status": "interrupted", "interrupt": payload}
        return {
            "run_id": run_id,
            "status": "completed",
            "report_status": out.get("report_status"),
            "published_report_path": out.get("published_report_path"),
            "published_workbench_path": out.get("published_workbench_path"),
        }


class WorkbenchServer:
    """Lightweight localhost popup UI server backed by ThreadingHTTPServer."""

    def __init__(
        self,
        manager: Optional[WorkflowSessionManager] = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        self.manager = manager or WorkflowSessionManager()
        self.host = host
        self.port = port
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, *, background: bool = True) -> tuple[str, int]:
        manager = self.manager

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_html(self, code: int, text: str) -> None:
                body = text.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_bytes(
                self,
                code: int,
                content_type: str,
                data: bytes,
                filename: Optional[str] = None,
            ) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                if filename:
                    self.send_header(
                        "Content-Disposition",
                        f'attachment; filename="{filename}"',
                    )
                self.end_headers()
                self.wfile.write(data)

            def _send_sse(self, events: List[Tuple[str, Any]]) -> None:
                chunks: List[str] = []
                for ev_name, payload in events:
                    data_str = json.dumps(payload, ensure_ascii=False)
                    chunks.append(f"event: {ev_name}\ndata: {data_str}\n\n")
                body = "".join(chunks).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path == "/":
                    self._send_html(HTTPStatus.OK, _WEB_UI_HTML)
                    return
                if parsed.path == "/assets/hero_research.png":
                    asset_file = _ASSETS_DIR / "hero_research.png"
                    if asset_file.is_file():
                        self._send_bytes(HTTPStatus.OK, "image/png", asset_file.read_bytes())
                    else:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Asset not found"})
                    return
                if parsed.path == "/ok":
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return
                if parsed.path == "/info":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "version": "0.1.0",
                            "graphs": {"specaudit": "specaudit"},
                        },
                    )
                    return
                parts = [p for p in parsed.path.split("/") if p]
                if len(parts) == 2 and parts == ["api", "runs"]:
                    self._send_json(HTTPStatus.OK, manager.list_runs())
                    return
                if len(parts) == 2 and parts == ["api", "reports"]:
                    self._send_json(HTTPStatus.OK, manager.list_reports())
                    return
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "detail":
                    try:
                        self._send_json(HTTPStatus.OK, manager.get_run_detail(parts[2]))
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    return
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "chat":
                    try:
                        self._send_json(HTTPStatus.OK, manager.get_chat_history(parts[2]))
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    return
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "progress":
                    try:
                        self._send_json(HTTPStatus.OK, manager.get_run_progress(parts[2]))
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    return
                if len(parts) == 2 and parts[0] == "threads":
                    try:
                        self._send_json(HTTPStatus.OK, manager.protocol_adapter.get_langgraph_thread(parts[1]))
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Thread not found"})
                    return
                if len(parts) == 3 and parts[0] == "threads" and parts[2] == "state":
                    try:
                        self._send_json(HTTPStatus.OK, manager.protocol_adapter.get_langgraph_thread_state(parts[1]))
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Thread not found"})
                    return
                if len(parts) == 3 and parts[0] == "runs" and parts[2] == "workbench":
                    try:
                        html_text = manager.get_workbench_html(parts[1])
                        self._send_html(HTTPStatus.OK, html_text)
                    except KeyError:
                        self._send_html(HTTPStatus.NOT_FOUND, "<h1>Run not found</h1>")
                    return
                if (
                    len(parts) == 4
                    and parts[0] == "runs"
                    and parts[2] == "export"
                    and parts[3] == "worksheets.xlsx"
                ):
                    try:
                        fname, payload = manager.export_xlsx_bytes(parts[1])
                        self._send_bytes(
                            HTTPStatus.OK,
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            payload,
                            filename=fname,
                        )
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    return
                if (
                    len(parts) == 4
                    and parts[0] == "runs"
                    and parts[2] == "export"
                    and parts[3] == "report.docx"
                ):
                    try:
                        fname, payload = manager.export_docx_bytes(parts[1])
                        self._send_bytes(
                            HTTPStatus.OK,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            payload,
                            filename=fname,
                        )
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    return
                if (
                    len(parts) == 4
                    and parts[0] == "runs"
                    and parts[2] == "export"
                    and parts[3] == "report.json"
                ):
                    try:
                        fname, payload = manager.export_report_json_bytes(parts[1])
                        self._send_bytes(
                            HTTPStatus.OK,
                            "application/json; charset=utf-8",
                            payload,
                            filename=fname,
                        )
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    return
                if (
                    len(parts) == 5
                    and parts[:3] == ["api", "protocol", "threads"]
                    and parts[4] == "state"
                ):
                    try:
                        self._send_json(HTTPStatus.OK, manager.get_protocol_state(parts[3]))
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Thread not found"})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                    return

                parsed = urlparse(self.path)
                if parsed.path == "/assistants/search":
                    self._send_json(
                        HTTPStatus.OK,
                        [
                            {
                                "assistant_id": "specaudit",
                                "graph_id": "specaudit",
                                "config": {},
                                "metadata": {},
                                "name": "SpecAudit-Agent",
                                "created_at": "2026-12-04T00:00:00Z",
                                "updated_at": "2026-12-04T00:00:00Z",
                                "version": 1,
                            }
                        ],
                    )
                    return
                if parsed.path == "/threads":
                    try:
                        thread = manager.protocol_adapter.create_empty_thread(
                            thread_id=data.get("thread_id"),
                            metadata=data.get("metadata"),
                            if_exists=str(data.get("if_exists") or "raise"),
                        )
                        self._send_json(HTTPStatus.OK, thread)
                    except FileExistsError:
                        self._send_json(HTTPStatus.CONFLICT, {"detail": "Thread already exists"})
                    return
                if parsed.path == "/api/start":
                    raw_req = str(data.get("raw_request") or "")
                    try:
                        res = manager.start_run(
                            raw_req,
                            brief_overrides=data.get("brief"),
                            auto_publish=bool(data.get("auto_publish", False)),
                            strict_llm=bool(data.get("strict_llm", False)),
                        )
                        self._send_json(HTTPStatus.OK, res)
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": str(exc), "error_type": type(exc).__name__},
                        )
                    return
                if parsed.path == "/api/start_async":
                    raw_req = str(data.get("raw_request") or "")
                    try:
                        res = manager.start_async_run(
                            raw_req,
                            brief_overrides=data.get("brief"),
                            auto_publish=bool(data.get("auto_publish", False)),
                            strict_llm=bool(data.get("strict_llm", False)),
                        )
                        self._send_json(HTTPStatus.OK, res)
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": str(exc), "error_type": type(exc).__name__},
                        )
                    return
                if parsed.path == "/api/chat_turn":
                    msg = str(data.get("message") or "")
                    try:
                        res = manager.handle_chat_turn(
                            msg,
                            run_id=data.get("run_id"),
                            force_action=data.get("force_action"),
                            plan_seed=data.get("plan_seed"),
                            strict_llm=bool(data.get("strict_llm", False)),
                        )
                        self._send_json(HTTPStatus.OK, res)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": str(exc), "error_type": type(exc).__name__},
                        )
                    return
                if parsed.path == "/api/chat_turn_async":
                    msg = str(data.get("message") or "")
                    try:
                        res = manager.start_async_chat_turn(
                            msg,
                            run_id=data.get("run_id"),
                            force_action=data.get("force_action"),
                            plan_seed=data.get("plan_seed"),
                            strict_llm=bool(data.get("strict_llm", False)),
                        )
                        self._send_json(HTTPStatus.OK, res)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": str(exc), "error_type": type(exc).__name__},
                        )
                    return
                if parsed.path == "/api/resume":
                    run_id = str(data.get("run_id") or "")
                    try:
                        res = manager.resume_run(run_id, data.get("resume"))
                        self._send_json(HTTPStatus.OK, res)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": str(exc), "error_type": type(exc).__name__},
                        )
                    return
                if parsed.path == "/api/resume_async":
                    run_id = str(data.get("run_id") or "")
                    try:
                        res = manager.start_async_resume(run_id, data.get("resume"))
                        self._send_json(HTTPStatus.OK, res)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": str(exc), "error_type": type(exc).__name__},
                        )
                    return
                if parsed.path == "/api/followup_async":
                    run_id = str(data.get("run_id") or "")
                    message = str(data.get("message") or "")
                    try:
                        res = manager.start_async_followup(
                            run_id,
                            message,
                            strict_llm=bool(data.get("strict_llm", False)),
                        )
                        self._send_json(HTTPStatus.OK, res)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": str(exc), "error_type": type(exc).__name__},
                        )
                    return
                if parsed.path == "/api/followup":
                    run_id = str(data.get("run_id") or "")
                    message = str(data.get("message") or "")
                    try:
                        res = manager.follow_up_run(
                            run_id,
                            message,
                            strict_llm=bool(data.get("strict_llm", False)),
                        )
                        self._send_json(HTTPStatus.OK, res)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": str(exc), "error_type": type(exc).__name__},
                        )
                    return
                parts = [p for p in parsed.path.split("/") if p]
                if len(parts) == 4 and parts[0] == "threads" and parts[2] == "runs" and parts[3] == "wait":
                    try:
                        res = manager.protocol_adapter.run_thread_wait(
                            parts[1],
                            input_data=data.get("input"),
                            command=data.get("command"),
                        )
                        self._send_json(HTTPStatus.OK, res)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Thread not found"})
                    return
                if len(parts) == 4 and parts[0] == "threads" and parts[2] == "runs" and parts[3] == "stream":
                    try:
                        events = manager.protocol_adapter.stream_thread_sse(
                            parts[1],
                            input_data=data.get("input"),
                            command=data.get("command"),
                        )
                        self._send_sse(events)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Thread not found"})
                    return
                if (
                    len(parts) == 5
                    and parts[:3] == ["api", "protocol", "threads"]
                    and parts[4] == "audit-trail"
                ):
                    try:
                        res = manager.submit_audit_trail(parts[3], data)
                        self._send_json(HTTPStatus.OK, res)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Thread not found"})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        actual_host, actual_port = self._httpd.server_address[:2]
        if background:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
        else:
            self._httpd.serve_forever()
        return str(actual_host), int(actual_port)

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        self.manager.close_all()
