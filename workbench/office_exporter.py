"""Pure-stdlib OOXML exporters (.xlsx worksheets and .docx formal report) with external_demo redaction."""

from __future__ import annotations

import html
import re
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse
from zipfile import ZIP_DEFLATED, ZipFile

from core.db import RunDatabase
from core.env import LocalIsolatedEnv
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    CalculationWorksheet,
    EvidenceRecord,
    ResearchBrief,
)
from core.synthesizer import SCENARIO_LABELS, first_nonempty_line
from core.verifier import is_claim_exportable, is_claim_publishable

_INVALID_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Minimal 5x7 uppercase/ASCII bitmap glyphs for crisp chart labels with zero binary/font dependencies.
_FONT_5X7: Dict[str, Tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "00110", "00100", "01000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _xml_safe(value: object) -> str:
    cleaned = _INVALID_XML_CHARS_RE.sub("", "" if value is None else str(value))
    return html.escape(cleaned, quote=True)


def _safe_http_url(url: str) -> Optional[str]:
    parsed = urlparse((url or "").strip())
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return parsed.geturl()
    return None


def _col_letter(col_idx: int) -> str:
    """Convert 1-based column index to Excel column letters (1 -> A, 27 -> AA)."""
    out = ""
    n = col_idx
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    head = tag + payload
    return struct.pack(">I", len(payload)) + head + struct.pack(">I", zlib.crc32(head) & 0xFFFFFFFF)


def _draw_rect(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rgb: Tuple[int, int, int],
) -> None:
    r, g, b = rgb
    cx0, cx1 = max(0, x0), min(width, x1)
    cy0, cy1 = max(0, y0), min(height, y1)
    for y in range(cy0, cy1):
        row_off = y * width * 3
        for x in range(cx0, cx1):
            idx = row_off + x * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b


def _draw_text(
    buf: bytearray,
    width: int,
    height: int,
    x: int,
    y: int,
    text: str,
    rgb: Tuple[int, int, int],
    scale: int = 2,
) -> None:
    cursor = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, bits in enumerate(glyph):
            for col_idx, bit in enumerate(bits):
                if bit == "1":
                    _draw_rect(
                        buf,
                        width,
                        height,
                        cursor + col_idx * scale,
                        y + row_idx * scale,
                        cursor + (col_idx + 1) * scale,
                        y + (row_idx + 1) * scale,
                        rgb,
                    )
        cursor += 6 * scale


def render_comparison_chart_png(spec_rows: List[Dict[str, Any]]) -> Optional[bytes]:
    """Render a side-by-side PNG bar chart comparing Launch Price (CNY) and Battery (mAh)."""
    priced = [(str(r["sku_name"]), float(r["price_cny"])) for r in spec_rows if isinstance(r.get("price_cny"), (int, float))]
    batteries = [(str(r["sku_name"]), float(r["battery_mah"])) for r in spec_rows if isinstance(r.get("battery_mah"), (int, float))]
    if len(priced) < 2 and len(batteries) < 2:
        return None

    width, height = 960, max(240, 88 + max(len(priced), len(batteries)) * 46)
    buf = bytearray([255] * (width * height * 3))
    navy = (20, 36, 58)
    slate = (82, 98, 117)
    amber = (180, 123, 43)
    grid = (226, 232, 240)
    muted = (100, 116, 139)

    def _draw_panel(
        panel_x: int,
        title: str,
        items: List[Tuple[str, float]],
        *,
        highlight_min: bool,
    ) -> None:
        if not items:
            return
        _draw_text(buf, width, height, panel_x + 12, 18, title, navy, scale=2)
        max_val = max(val for _, val in items) * 1.15 or 1.0
        target_best = min(val for _, val in items) if highlight_min else max(val for _, val in items)
        bar_x0 = panel_x + 160
        bar_max_w = 240
        for tick in (0.0, 0.5, 1.0):
            gx = bar_x0 + int(bar_max_w * tick)
            _draw_rect(buf, width, height, gx, 48, gx + 1, height - 34, grid)
            lbl = f"{int(round(max_val * tick))}"
            _draw_text(buf, width, height, max(panel_x + 12, gx - 10), height - 24, lbl, muted, scale=1)

        for idx, (sku, val) in enumerate(items):
            ry = 62 + idx * 42
            label = sku[:14]
            _draw_text(buf, width, height, panel_x + 12, ry + 6, label, navy, scale=1)
            bw = max(8, int((val / max_val) * bar_max_w))
            color = amber if val == target_best else slate
            _draw_rect(buf, width, height, bar_x0, ry, bar_x0 + bw, ry + 24, color)
            val_lbl = f"{int(val) if val.is_integer() else round(val, 1)}"
            _draw_text(buf, width, height, bar_x0 + bw + 8, ry + 6, val_lbl, navy, scale=2)

    _draw_panel(10, "LAUNCH PRICE (CNY)", priced, highlight_min=True)
    _draw_panel(490, "BATTERY (MAH)", batteries, highlight_min=False)

    raw_rows = bytearray()
    stride = width * 3
    for y in range(height):
        raw_rows.append(0)
        start = y * stride
        raw_rows.extend(buf[start : start + stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=6))
        + _png_chunk(b"IEND", b"")
    )


def _gather_export_context(
    env: LocalIsolatedEnv,
    db: RunDatabase,
    *,
    brief_dict: Dict[str, Any],
    plan_dict: Dict[str, Any],
    export_mode: str,
    only_publishable: bool,
) -> Dict[str, Any]:
    is_external = export_mode == "external_demo"
    evidences = db.list_evidence(exclude_internal=is_external)
    ev_by_id: Dict[str, EvidenceRecord] = {e.evidence_id: e for e in evidences}

    all_claims = db.list_claims()
    claims: List[AuditableClaim] = []
    for c in all_claims:
        if not is_claim_exportable(c, db, export_mode):
            continue
        if only_publishable and not is_claim_publishable(c):
            continue
        claims.append(c)

    exported_cids = {c.claim_id for c in claims}
    recs: List[ActionRecommendation] = [
        r
        for r in db.list_recommendations()
        if (not only_publishable or r.publishable)
        and all(cid in exported_cids for cid in r.supporting_claim_ids)
    ]

    ws_ids = {c.worksheet_id for c in claims if c.worksheet_id}
    if not only_publishable:
        for wid in ("ws_price_diff", "ws_ltpo_support", "ws_battery_gradient", "ws_voc_rate"):
            ws_obj = db.get_worksheet(wid)
            if ws_obj is not None:
                ws_ids.add(wid)

    worksheets: List[CalculationWorksheet] = []
    for wid in sorted(ws_ids):
        ws = db.get_worksheet(wid)
        if ws is None:
            continue
        inp_ev_ids = [
            str(inp.get("evidence_id") or "")
            for inp in ws.input_records
            if inp.get("evidence_id")
        ]
        if is_external and any(eid not in ev_by_id for eid in inp_ev_ids):
            continue
        worksheets.append(ws)

    candidate_skus = [
        item
        for item in (plan_dict.get("candidate_skus") or [])
        if not (is_external and str(item.get("sku_name", "")).startswith("Internal_"))
    ]

    spec_rows: List[Dict[str, Any]] = []
    for item in candidate_skus:
        sku = str(item.get("sku_name") or "")
        specs = db.get_specs(sku)
        primary_ev_id = ""
        for field in ("price_cny", "supports_ltpo", "battery_mah", "charging_w", "ram_gb"):
            if field in specs and specs[field].get("evidence_id"):
                primary_ev_id = str(specs[field]["evidence_id"])
                break
        if is_external and primary_ev_id and primary_ev_id not in ev_by_id:
            continue
        ev_rec = ev_by_id.get(primary_ev_id)
        price_meta = specs.get("price_cny", {})
        conds = price_meta.get("comparable_conditions") or {}
        spec_rows.append(
            {
                "sku_name": sku,
                "role": str(item.get("role") or "对照机型"),
                "selection_reason": str(item.get("selection_reason") or ""),
                "price_cny": specs.get("price_cny", {}).get("value"),
                "ram_gb": specs.get("ram_gb", {}).get("value"),
                "storage_gb": specs.get("storage_gb", {}).get("value"),
                "display_refresh_hz": specs.get("display_refresh_hz", {}).get("value"),
                "supports_ltpo": specs.get("supports_ltpo", {}).get("value"),
                "battery_mah": specs.get("battery_mah", {}).get("value"),
                "charging_w": specs.get("charging_w", {}).get("value"),
                "channel": str(conds.get("channel") or (ev_rec.channel if ev_rec else "")),
                "price_type": str(conds.get("price_type") or (ev_rec.price_type or "" if ev_rec else "")),
                "evidence_id": primary_ev_id,
                "original_url": ev_rec.original_url if ev_rec else "",
                "captured_at": ev_rec.captured_at if ev_rec else "",
                "sha256": ev_rec.sha256 if ev_rec else "",
            }
        )

    excerpts: Dict[str, str] = {}
    for ev in evidences:
        line = first_nonempty_line(env, ev)
        excerpts[ev.evidence_id] = line or ""

    return {
        "is_external": is_external,
        "evidences": evidences,
        "ev_by_id": ev_by_id,
        "claims": claims,
        "recs": recs,
        "worksheets": worksheets,
        "candidate_skus": candidate_skus,
        "spec_rows": spec_rows,
        "excerpts": excerpts,
        "brief": ResearchBrief.model_validate(brief_dict),
    }


def _xlsx_sheet_xml(
    rows: Sequence[Sequence[Tuple[Any, int, Optional[str]]]],
    col_widths: Sequence[float],
    hyperlink_rels: List[Tuple[str, str]],
) -> str:
    cols_xml = "".join(
        f'<col min="{idx}" max="{idx}" width="{w}" customWidth="1"/>'
        for idx, w in enumerate(col_widths, start=1)
    )
    row_xml_parts: List[str] = []
    hyperlinks_xml: List[str] = []
    for r_idx, row in enumerate(rows, start=1):
        cells_xml: List[str] = []
        for c_idx, (val, style_id, url) in enumerate(row, start=1):
            coord = f"{_col_letter(c_idx)}{r_idx}"
            if url:
                safe_url = _safe_http_url(url)
                if safe_url:
                    rid = f"rId{len(hyperlink_rels) + 1}"
                    hyperlink_rels.append((rid, safe_url))
                    hyperlinks_xml.append(f'<hyperlink ref="{coord}" r:id="{rid}"/>')
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                cells_xml.append(f'<c r="{coord}" s="{style_id}"><v>{val}</v></c>')
            else:
                txt = "" if val is None else str(val)
                cells_xml.append(
                    f'<c r="{coord}" t="inlineStr" s="{style_id}"><is><t xml:space="preserve">{_xml_safe(txt)}</t></is></c>'
                )
        row_xml_parts.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

    hl_block = f'<hyperlinks>{"".join(hyperlinks_xml)}</hyperlinks>' if hyperlinks_xml else ""
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
        f'<cols>{cols_xml}</cols>'
        f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
        f'{hl_block}'
        '</worksheet>'
    )


def export_worksheets_xlsx(
    env: LocalIsolatedEnv,
    db: RunDatabase,
    *,
    output_rel_path: str,
    run_id: str,
    brief_dict: Dict[str, Any],
    plan_dict: Dict[str, Any],
    report_version: int,
    export_mode: str = "internal_review",
    only_publishable: bool = False,
) -> Path:
    """Export an audit-ready 4-sheet Excel (.xlsx) workbook with claims, spec matrix, formulas, and URLs."""
    _ = run_id, report_version
    ctx = _gather_export_context(
        env,
        db,
        brief_dict=brief_dict,
        plan_dict=plan_dict,
        export_mode=export_mode,
        only_publishable=only_publishable,
    )
    ev_by_id: Dict[str, EvidenceRecord] = ctx["ev_by_id"]

    # Sheet 1: 核心结论与审阅
    s1_rows: List[List[Tuple[Any, int, Optional[str]]]] = [
        [
            ("结论编号", 1, None),
            ("子问题", 1, None),
            ("类型", 1, None),
            ("核心结论", 1, None),
            ("业务影响", 1, None),
            ("L1 核验", 1, None),
            ("L2 审计", 1, None),
            ("L3 人工审阅", 1, None),
            ("审阅批注", 1, None),
            ("核算底稿", 1, None),
            ("证据编号", 1, None),
            ("对照原文链接", 1, None),
            ("原文定位引用", 1, None),
            ("边界与反例", 1, None),
        ]
    ]
    for c in ctx["claims"]:
        ver = c.verification
        l1_ok = ver.source_exists and ver.quote_exact_match and ver.numeric_consistent != "fail" and not ver.level1_errors
        ev_ids = [sp.evidence_id for sp in c.evidence_spans]
        quotes = " | ".join(sp.exact_quote for sp in c.evidence_spans)
        primary_ev = ev_by_id.get(ev_ids[0]) if ev_ids else None
        primary_url = primary_ev.original_url if primary_ev else ""
        url_cell: Tuple[Any, int, Optional[str]] = (primary_url or "-", 4 if _safe_http_url(primary_url) else 2, primary_url or None)
        s1_rows.append(
            [
                (c.claim_id, 2, None),
                (c.sub_question_id, 2, None),
                (c.claim_type, 2, None),
                (c.claim_text, 2, None),
                (c.business_impact, 2, None),
                ("已核实" if l1_ok else "未通过", 5 if l1_ok else 2, None),
                (ver.semantic_support, 2, None),
                (ver.human_review, 5 if ver.human_review == "approved" else 2, None),
                (ver.reviewer_comment or "", 2, None),
                (c.worksheet_id or "-", 2, None),
                (", ".join(ev_ids), 2, None),
                url_cell,
                (quotes, 2, None),
                ("；".join(c.limitations_and_counterexamples), 2, None),
            ]
        )

    # Sheet 2: 参数对比矩阵
    s2_rows: List[List[Tuple[Any, int, Optional[str]]]] = [
        [
            ("机型", 1, None),
            ("对比角色", 1, None),
            ("选品理由", 1, None),
            ("官方首发价(CNY)", 1, None),
            ("内存(GB)", 1, None),
            ("存储(GB)", 1, None),
            ("120Hz LTPO", 1, None),
            ("电池容量(mAh)", 1, None),
            ("标注快充(W)", 1, None),
            ("价格口径", 1, None),
            ("证据编号", 1, None),
            ("对照原文链接", 1, None),
            ("取证时间", 1, None),
            ("快照 SHA-256", 1, None),
        ]
    ]
    for sr in ctx["spec_rows"]:
        ltpo_str = "支持" if sr["supports_ltpo"] is True else ("不支持" if sr["supports_ltpo"] is False else "N/A")
        url = str(sr["original_url"] or "")
        s2_rows.append(
            [
                (sr["sku_name"], 2, None),
                (sr["role"], 2, None),
                (sr["selection_reason"], 2, None),
                (sr["price_cny"] if sr["price_cny"] is not None else "N/A", 3 if sr["price_cny"] is not None else 2, None),
                (sr["ram_gb"] if sr["ram_gb"] is not None else "N/A", 3 if sr["ram_gb"] is not None else 2, None),
                (sr["storage_gb"] if sr["storage_gb"] is not None else "N/A", 3 if sr["storage_gb"] is not None else 2, None),
                (ltpo_str, 2, None),
                (sr["battery_mah"] if sr["battery_mah"] is not None else "N/A", 3 if sr["battery_mah"] is not None else 2, None),
                (sr["charging_w"] if sr["charging_w"] is not None else "N/A", 3 if sr["charging_w"] is not None else 2, None),
                (f"{sr['channel']} / {sr['price_type']}".strip(" /"), 2, None),
                (sr["evidence_id"] or "-", 2, None),
                (url or "-", 4 if _safe_http_url(url) else 2, url or None),
                (sr["captured_at"] or "-", 2, None),
                (sr["sha256"][:16] if sr["sha256"] else "-", 2, None),
            ]
        )

    # Sheet 3: 核算底稿与公式
    s3_rows: List[List[Tuple[Any, int, Optional[str]]]] = [
        [
            ("底稿编号", 1, None),
            ("指标名称", 1, None),
            ("标准口径陈述", 1, None),
            ("计算公式", 1, None),
            ("结果", 1, None),
            ("单位", 1, None),
            ("样本分母", 1, None),
            ("比较条件口径", 1, None),
            ("输入明细", 1, None),
            ("归因与口径说明", 1, None),
            ("首要证据链接", 1, None),
        ]
    ]
    for ws in ctx["worksheets"]:
        first_ev_id = ""
        for inp in ws.input_records:
            if inp.get("evidence_id"):
                first_ev_id = str(inp["evidence_id"])
                break
        first_url = ev_by_id[first_ev_id].original_url if first_ev_id in ev_by_id else ""
        s3_rows.append(
            [
                (ws.worksheet_id, 2, None),
                (ws.metric_name, 2, None),
                (ws.canonical_statement or "", 2, None),
                (ws.formula, 2, None),
                (ws.result, 3 if isinstance(ws.result, (int, float)) else 2, None),
                (ws.unit, 2, None),
                (ws.denominator if ws.denominator is not None else "-", 3 if ws.denominator is not None else 2, None),
                (", ".join(f"{k}={v}" for k, v in ws.comparable_conditions.items()), 2, None),
                ("; ".join(f"{r.get('sku_name', r.get('topic', ''))}:{r.get('value', r.get('matched_count', ''))}({r.get('evidence_id', '')})" for r in ws.input_records), 2, None),
                (ws.attribution_note or "", 2, None),
                (first_url or "-", 4 if _safe_http_url(first_url) else 2, first_url or None),
            ]
        )

    # Sheet 4: 信源台账
    s4_rows: List[List[Tuple[Any, int, Optional[str]]]] = [
        [
            ("证据编号", 1, None),
            ("关联机型", 1, None),
            ("信源类型", 1, None),
            ("权限分级", 1, None),
            ("渠道", 1, None),
            ("价格类型", 1, None),
            ("发布日期", 1, None),
            ("取证时间", 1, None),
            ("对照原文链接", 1, None),
            ("快照 SHA-256", 1, None),
            ("原文首行摘要", 1, None),
        ]
    ]
    for ev in ctx["evidences"]:
        s4_rows.append(
            [
                (ev.evidence_id, 2, None),
                (ev.sku_name, 2, None),
                (ev.source_type, 2, None),
                (ev.sensitivity, 2, None),
                (ev.channel, 2, None),
                (ev.price_type or "-", 2, None),
                (ev.published_at or "-", 2, None),
                (ev.captured_at, 2, None),
                (ev.original_url, 4 if _safe_http_url(ev.original_url) else 2, ev.original_url),
                (ev.sha256, 2, None),
                (ctx["excerpts"].get(ev.evidence_id, ""), 2, None),
            ]
        )

    sheets_spec = [
        ("核心结论与审阅", s1_rows, [12, 14, 10, 44, 34, 10, 12, 12, 24, 16, 16, 36, 40, 42]),
        ("参数对比矩阵", s2_rows, [16, 18, 32, 14, 10, 10, 12, 14, 12, 22, 12, 36, 22, 18]),
        ("核算底稿与公式", s3_rows, [18, 22, 34, 28, 12, 10, 10, 28, 34, 36, 36]),
        ("信源台账", s4_rows, [12, 16, 16, 12, 14, 12, 14, 22, 40, 20, 48]),
    ]

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="4">'
        '<font><sz val="10"/><color rgb="FF14243A"/><name val="PingFang SC"/></font>'
        '<font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="PingFang SC"/></font>'
        '<font><u/><sz val="10"/><color rgb="FF2459C8"/><name val="PingFang SC"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF166534"/><name val="PingFang SC"/></font>'
        '</fonts>'
        '<fills count="5">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF14243A"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFF8FAFC"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFDCFCE7"/></patternFill></fill>'
        '</fills>'
        '<borders count="2">'
        '<border><left/><right/><top/><bottom/><diagonal/></border>'
        '<border>'
        '<left style="thin"><color rgb="FFE2E8F0"/></left>'
        '<right style="thin"><color rgb="FFE2E8F0"/></right>'
        '<top style="thin"><color rgb="FFE2E8F0"/></top>'
        '<bottom style="thin"><color rgb="FFE2E8F0"/></bottom>'
        '<diagonal/>'
        '</border>'
        '</borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="6">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="top"/></xf>'
        '<xf numFmtId="0" fontId="2" fillId="0" borderId="1" xfId="0" applyFont="1" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="3" fillId="4" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="top"/></xf>'
        '</cellXfs>'
        '</styleSheet>'
    )

    out_path = env.resolve_path(output_rel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out_path, "w", compression=ZIP_DEFLATED) as zf:
        ct_overrides = [
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
        ]
        wb_sheets = []
        wb_rels = ['<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>']

        for idx, (sheet_name, rows, widths) in enumerate(sheets_spec, start=1):
            hl_rels: List[Tuple[str, str]] = []
            sheet_xml = _xlsx_sheet_xml(rows, widths, hl_rels)
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml)
            ct_overrides.append(
                f'<Override PartName="/xl/worksheets/sheet{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
            wb_sheets.append(f'<sheet name="{_xml_safe(sheet_name)}" sheetId="{idx}" r:id="rIdSheet{idx}"/>')
            wb_rels.append(
                f'<Relationship Id="rIdSheet{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{idx}.xml"/>'
            )
            if hl_rels:
                rels_xml = (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    + "".join(
                        f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="{_xml_safe(url)}" TargetMode="External"/>'
                        for rid, url in hl_rels
                    )
                    + "</Relationships>"
                )
                zf.writestr(f"xl/worksheets/_rels/sheet{idx}.xml.rels", rels_xml)

        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            + "".join(ct_overrides)
            + "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdWb" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/workbook" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(wb_sheets)}</sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(wb_rels)
            + "</Relationships>",
        )
        zf.writestr("xl/styles.xml", styles_xml)
    return out_path


def _docx_run(
    text: str,
    *,
    bold: bool = False,
    color: str = "1F2937",
    size_half_pts: int = 20,
    highlight_fill: Optional[str] = None,
    underline: bool = False,
) -> str:
    rpr_parts = [
        '<w:rFonts w:ascii="PingFang SC" w:eastAsia="PingFang SC" w:hAnsi="PingFang SC"/>',
        f'<w:color w:val="{color}"/>',
        f'<w:sz w:val="{size_half_pts}"/><w:szCs w:val="{size_half_pts}"/>',
    ]
    if bold:
        rpr_parts.append("<w:b/><w:bCs/>")
    if underline:
        rpr_parts.append('<w:u w:val="single"/>')
    if highlight_fill:
        rpr_parts.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{highlight_fill}"/>')
    return f'<w:r><w:rPr>{"".join(rpr_parts)}</w:rPr><w:t xml:space="preserve">{_xml_safe(text)}</w:t></w:r>'


def _docx_p(
    runs_xml: str,
    *,
    space_before: int = 0,
    space_after: int = 120,
    bottom_border_color: Optional[str] = None,
    shading_fill: Optional[str] = None,
    align: Optional[str] = None,
) -> str:
    ppr_parts = [f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="300" w:lineRule="auto"/>']
    if bottom_border_color:
        ppr_parts.append(f'<w:pBdr><w:bottom w:val="single" w:sz="12" w:space="6" w:color="{bottom_border_color}"/></w:pBdr>')
    if shading_fill:
        ppr_parts.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shading_fill}"/>')
    if align:
        ppr_parts.append(f'<w:jc w:val="{align}"/>')
    return f'<w:p><w:pPr>{"".join(ppr_parts)}</w:pPr>{runs_xml}</w:p>'


def _docx_hyperlink(rid: str, label: str, *, size_half_pts: int = 19) -> str:
    return f'<w:hyperlink r:id="{rid}" w:history="1">{_docx_run(label, color="2459C8", size_half_pts=size_half_pts, underline=True)}</w:hyperlink>'


def _docx_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_dxa: Sequence[int],
) -> str:
    total_w = sum(col_widths_dxa)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths_dxa)
    trs: List[str] = []

    hdr_tcs = "".join(
        f'<w:tc><w:tcPr><w:tcW w:w="{col_widths_dxa[i]}" w:type="dxa"/>'
        f'<w:shd w:val="clear" w:color="auto" w:fill="1A1D21"/>'
        f'<w:tcMar><w:top w:w="90" w:type="dxa"/><w:bottom w:w="90" w:type="dxa"/><w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>'
        f'</w:tcPr>{_docx_p(_docx_run(h, bold=True, color="FFFFFF", size_half_pts=18), space_after=0)}</w:tc>'
        for i, h in enumerate(headers)
    )
    trs.append(f"<w:tr><w:trPr><w:tblHeader/></w:trPr>{hdr_tcs}</w:tr>")

    for r_idx, row in enumerate(rows):
        fill = "F7F8FA" if r_idx % 2 == 1 else "FFFFFF"
        tcs = "".join(
            f'<w:tc><w:tcPr><w:tcW w:w="{col_widths_dxa[i]}" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
            f'<w:tcMar><w:top w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/><w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>'
            f'</w:tcPr>{cell_xml if cell_xml.startswith("<w:p>") else _docx_p(_docx_run(cell_xml, size_half_pts=18), space_after=0)}</w:tc>'
            for i, cell_xml in enumerate(row)
        )
        trs.append(f"<w:tr>{tcs}</w:tr>")

    return (
        '<w:tbl><w:tblPr>'
        f'<w:tblW w:w="{total_w}" w:type="dxa"/>'
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="1A1D21"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
        f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>'
    )


def _docx_bullet_runs(text: str) -> str:
    """Format a Markdown-style '**lead**：rest' bullet into bold-lead Word runs."""
    clean = str(text or "").strip()
    if clean.startswith("**") and "**" in clean[2:]:
        end_idx = clean.find("**", 2)
        lead = clean[2:end_idx]
        rest = clean[end_idx + 2 :]
        return _docx_run(f"• {lead}", bold=True, color="111827", size_half_pts=20) + _docx_run(
            rest, color="374151", size_half_pts=20
        )
    return _docx_run(f"• {clean}", color="374151", size_half_pts=20)


def export_report_docx(
    env: LocalIsolatedEnv,
    db: RunDatabase,
    *,
    output_rel_path: str,
    run_id: str,
    brief_dict: Dict[str, Any],
    plan_dict: Dict[str, Any],
    plan_version: int,
    report_version: int,
    report_content_sha256: str,
    export_mode: str = "internal_review",
    analysis_gaps: Optional[List[str]] = None,
    only_publishable: bool = False,
    written_report: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export an editorial Word (.docx) report faithfully matching SpecAudit-competitive-research-v2.docx."""
    ctx = _gather_export_context(
        env,
        db,
        brief_dict=brief_dict,
        plan_dict=plan_dict,
        export_mode=export_mode,
        only_publishable=only_publishable,
    )
    brief: ResearchBrief = ctx["brief"]
    is_external: bool = ctx["is_external"]
    ev_by_id: Dict[str, EvidenceRecord] = ctx["ev_by_id"]

    ext_rels: List[Tuple[str, str]] = []

    def _register_link(url: str) -> Optional[str]:
        safe = _safe_http_url(url)
        if not safe:
            return None
        rid = f"rIdExt{len(ext_rels) + 1}"
        ext_rels.append((rid, safe))
        return rid

    body_parts: List[str] = []

    # Brand header + gold rule (keep both VeriSpec and SpecAudit tokens)
    body_parts.append(
        _docx_p(
            _docx_run(" VS ", bold=True, color="FFFFFF", size_half_pts=18, highlight_fill="1A1D21")
            + _docx_run("  VeriSpec · SpecAudit 竞品调研", bold=True, color="14243A", size_half_pts=20)
            + _docx_run(
                "    对外公开演示版" if is_external else "    内部审阅归档版",
                color="64748B",
                size_half_pts=18,
            ),
            space_after=80,
            bottom_border_color="C58B2B",
        )
    )

    has_written = isinstance(written_report, dict) and bool(written_report.get("sections"))
    wr_data: Dict[str, Any] = dict(written_report or {}) if has_written else {}
    forbidden_terms = [c for c in brief.constraints if isinstance(c, str) and c.strip()] if is_external else []

    def _scrub(text: Any) -> str:
        val = "" if text is None else str(text)
        if not is_external:
            return val
        for term in forbidden_terms:
            val = val.replace(term, "[内部信息已脱敏]")
        return val

    n_skus = len(ctx["spec_rows"]) or len(ctx["candidate_skus"])
    default_title = f"{n_skus}款机型竞品调研报告" if n_skus else f"{brief.our_product} 竞品调研报告"
    title_text = _scrub(wr_data.get("title") or default_title)
    subtitle_text = _scrub(wr_data.get("subtitle") or f"{brief.target_market} · {SCENARIO_LABELS.get(brief.scenario, brief.scenario)}")
    body_parts.append(_docx_p(_docx_run(title_text, bold=True, color="111827", size_half_pts=40), space_before=140, space_after=60))
    body_parts.append(_docx_p(_docx_run(subtitle_text, color="475569", size_half_pts=20), space_after=80))
    tags_list = [str(t) for t in (wr_data.get("tags") or []) if str(t).strip()]
    if tags_list or wr_data.get("published_at"):
        tag_str = " · ".join(tags_list)
        pub_str = str(wr_data.get("published_at") or "")
        meta_line = "  |  ".join(p for p in (tag_str, pub_str) if p)
        body_parts.append(_docx_p(_docx_run(_scrub(meta_line), color="64748B", size_half_pts=17), space_after=140))

    if has_written:
        toc_items = [str(x) for x in (wr_data.get("toc") or []) if str(x).strip()]
        if not toc_items:
            toc_items = [str(s.get("heading") or "") for s in wr_data.get("sections", []) if isinstance(s, dict)]
        if toc_items:
            body_parts.append(
                _docx_p(_docx_run("本文目录", bold=True, color="14243A", size_half_pts=22), shading_fill="F1F5F9", space_before=60, space_after=40)
            )
            for item in toc_items:
                body_parts.append(
                    _docx_p(_docx_run(f"  ·  {_scrub(item)}", color="2459C8", size_half_pts=18), shading_fill="F8FAFC", space_after=30)
                )

    sku_names_txt = "、".join(str(s.get("sku_name") or "") for s in ctx["candidate_skus"]) or brief.our_product
    meta_rows = [
        ["业务场景", SCENARIO_LABELS.get(brief.scenario, brief.scenario)],
        ["对照样本", sku_names_txt],
        ["核心问题", brief.core_decision],
        ["目标人群", brief.target_users],
    ]
    if not is_external:
        meta_rows.append(["适用读者", brief.audience])
    body_parts.append(_docx_table(["报告信息", "范围与口径"], meta_rows, [2400, 6800]))

    def _h2(heading: str) -> str:
        return _docx_p(_docx_run(heading, bold=True, color="111827", size_half_pts=26), space_before=200, space_after=80)

    # 1. 执行摘要 / 引言
    body_parts.append(_h2("1. 执行摘要"))
    intro_text = _scrub(wr_data.get("introduction") or "")
    if intro_text.strip():
        body_parts.append(_docx_p(_docx_run("引言", bold=True, color="14243A", size_half_pts=22), space_before=40, space_after=60))
        for para in [p.strip() for p in intro_text.split("\n\n") if p.strip()]:
            body_parts.append(_docx_p(_docx_run(para, color="1F2937", size_half_pts=20), space_after=100))
    claims: List[AuditableClaim] = ctx["claims"]
    if claims:
        for c in claims:
            body_parts.append(_docx_p(_docx_run(f"• {c.claim_text}", size_half_pts=20), space_after=80))
    elif not intro_text.strip():
        body_parts.append(_docx_p(_docx_run("当前条件下暂无已发布结论，请先完成计划确认与人工终审。", color="64748B", size_half_pts=20)))

    # 2. 调研目标
    body_parts.append(_h2("2. 调研目标"))
    body_parts.append(
        _docx_p(
            _docx_run(
                f"围绕 {brief.our_product} 的核心业务判断（{brief.core_decision}），在 {brief.target_market} 口径下建立可追溯、可复算的样本基准。",
                size_half_pts=20,
            )
        )
    )

    # 3. 数据与方法
    body_parts.append(_h2("3. 数据与方法"))
    body_parts.append(
        _docx_p(
            _docx_run(
                "所有对照价格、硬件规格与用户口碑均来自保存的离线网页快照与官方公开资料；量化差异全部经 Python 确定性核算底稿生成并接受 L1 硬校验与 L2 独立审计。",
                size_half_pts=20,
            )
        )
    )
    for gap in (analysis_gaps or []):
        body_parts.append(_docx_p(_docx_run(f"口径缺口提示：{gap}", color="92400E", size_half_pts=18), shading_fill="FEF3C7"))

    # 4. 竞品对照
    body_parts.append(_h2("4. 竞品对照"))
    chart_png = render_comparison_chart_png(ctx["spec_rows"])
    if chart_png is not None:
        body_parts.append(
            _docx_p(
                '<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0" '
                'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
                '<wp:extent cx="5600000" cy="1950000"/>'
                '<wp:docPr id="1" name="ComparisonChart"/>'
                '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                '<pic:nvPicPr><pic:cNvPr id="1" name="chart1.png"/><pic:cNvPicPr/></pic:nvPicPr>'
                '<pic:blipFill><a:blip r:embed="rIdChart1"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="5600000" cy="1950000"/></a:xfrm>'
                '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
                '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>',
                align="center",
                space_after=60,
            )
        )
        body_parts.append(
            _docx_p(
                _docx_run("图 1 同版本官方首发价与标注电池容量对照（琥珀色标出最低首发价与最大电池容量）", color="64748B", size_half_pts=17),
                align="center",
                space_after=120,
            )
        )

    if ctx["spec_rows"]:
        matrix_rows: List[List[str]] = []
        for sr in ctx["spec_rows"]:
            ev_id = str(sr["evidence_id"] or "-")
            url = str(sr["original_url"] or "")
            rid = _register_link(url) if url else None
            ev_cell = (
                _docx_p(_docx_hyperlink(rid, ev_id, size_half_pts=18), space_after=0)
                if rid
                else ev_id
            )
            ltpo_txt = "支持" if sr["supports_ltpo"] is True else ("不支持" if sr["supports_ltpo"] is False else "N/A")
            price_txt = f"{int(sr['price_cny']):,} 元" if isinstance(sr["price_cny"], (int, float)) else "N/A"
            bat_txt = f"{int(sr['battery_mah']):,} mAh" if isinstance(sr["battery_mah"], (int, float)) else "N/A"
            chg_txt = f"{int(sr['charging_w'])} W" if isinstance(sr["charging_w"], (int, float)) else "N/A"
            hz_txt = f"{int(sr['display_refresh_hz'])} Hz" if isinstance(sr["display_refresh_hz"], (int, float)) else "-"
            matrix_rows.append([sr["sku_name"], price_txt, hz_txt, ltpo_txt, bat_txt, chg_txt, ev_cell])
        body_parts.append(
            _docx_table(
                ["机型", "首发价", "刷新率", "120Hz LTPO", "电池容量", "标注快充", "证据"],
                matrix_rows,
                [1800, 1300, 1100, 1300, 1400, 1200, 1100],
            )
        )

    # Full multi-paragraph editorial chapters generated by ReportWriterAgent
    if has_written:
        for ch in (wr_data.get("sections") or []):
            if not isinstance(ch, dict):
                continue
            ch_heading = _scrub(ch.get("heading") or "")
            if ch_heading:
                body_parts.append(_h2(ch_heading))
            lead_p = _scrub(ch.get("lead_paragraph") or "").strip()
            if lead_p:
                body_parts.append(_docx_p(_docx_run(lead_p, color="1F2937", size_half_pts=20), space_after=90))
            for sub in (ch.get("subsections") or []):
                if not isinstance(sub, dict):
                    continue
                sub_h = _scrub(sub.get("subheading") or "").strip()
                if sub_h:
                    body_parts.append(_docx_p(_docx_run(sub_h, bold=True, color="14243A", size_half_pts=22), space_before=80, space_after=50))
                for p in (sub.get("paragraphs") or []):
                    p_txt = _scrub(p).strip()
                    if p_txt:
                        body_parts.append(_docx_p(_docx_run(p_txt, color="1F2937", size_half_pts=20), space_after=80))
                for bp in (sub.get("bullet_points") or []):
                    bp_txt = _scrub(bp).strip()
                    if bp_txt:
                        body_parts.append(_docx_p(_docx_bullet_runs(bp_txt), space_after=60))
            takeaway_txt = _scrub(ch.get("takeaway") or "").strip()
            if takeaway_txt:
                body_parts.append(
                    _docx_p(
                        _docx_run("本章小结：", bold=True, color="1D4ED8", size_half_pts=19)
                        + _docx_run(takeaway_txt, color="1E3A8A", size_half_pts=19),
                        shading_fill="EFF6FF",
                        space_before=40,
                        space_after=120,
                    )
                )
        conclusion_txt = _scrub(wr_data.get("conclusion") or "").strip()
        if conclusion_txt:
            body_parts.append(_h2("结语"))
            for para in [p.strip() for p in conclusion_txt.split("\n\n") if p.strip()]:
                body_parts.append(_docx_p(_docx_run(para, color="1F2937", size_half_pts=20), space_after=90))

    # 5. 关键发现
    body_parts.append(_h2("5. 关键发现"))
    for c in claims:
        spans_txt = ", ".join(sp.evidence_id for sp in c.evidence_spans)
        body_parts.append(
            _docx_p(
                _docx_run(f"[{c.claim_id}] ", bold=True, color="2459C8", size_half_pts=20)
                + _docx_run(c.claim_text, size_half_pts=20)
                + _docx_run(f"（证据：{spans_txt}）", color="64748B", size_half_pts=18),
                space_after=60,
            )
        )
        if c.limitations_and_counterexamples:
            body_parts.append(
                _docx_p(
                    _docx_run(f"  边界/反例：{'；'.join(c.limitations_and_counterexamples)}", color="64748B", size_half_pts=18),
                    space_after=90,
                )
            )

    # 6. 建议与核验
    body_parts.append(_h2("6. 建议与核验"))
    recs: List[ActionRecommendation] = ctx["recs"]
    for rec in recs:
        body_parts.append(
            _docx_p(
                _docx_run(f"[{rec.action_tag}] ", bold=True, color="14243A", size_half_pts=20)
                + _docx_run(rec.recommendation_text, size_half_pts=20),
                space_after=60,
            )
        )
        body_parts.append(
            _docx_p(
                _docx_run(f"  预期收益：{rec.expected_benefit} | 取舍：{rec.tradeoffs} | 验证条件：{rec.validation_conditions}", color="475569", size_half_pts=18),
                space_after=100,
            )
        )

    for idx, ws in enumerate(ctx["worksheets"], start=1):
        ev_refs = ", ".join(str(inp["evidence_id"]) for inp in ws.input_records if inp.get("evidence_id"))
        body_parts.append(
            _docx_p(
                _docx_run(f"复算 {idx}  ", bold=True, color="14243A", size_half_pts=19)
                + _docx_run(f"{ws.formula} = {ws.result} {ws.unit}", size_half_pts=19)
                + _docx_run(f"（{ws.canonical_statement or ''}；对照 {ev_refs or ws.worksheet_id}）", color="64748B", size_half_pts=18),
                space_after=80,
            )
        )

    # Highlighted snapshot quote card matching Page 3 sample
    first_span = claims[0].evidence_spans[0] if claims and claims[0].evidence_spans else None
    if first_span and first_span.evidence_id in ev_by_id:
        ev = ev_by_id[first_span.evidence_id]
        body_parts.append(
            _docx_p(
                _docx_run(f"SpecAudit 溯源快照 | ID: {ev.evidence_id} | URL: {ev.original_url} | 抓取时间: {ev.captured_at}", color="475569", size_half_pts=16),
                shading_fill="F3F4F6",
                space_after=40,
            )
        )
        body_parts.append(
            _docx_p(
                _docx_run(first_span.exact_quote, size_half_pts=19, highlight_fill="FEF3C7"),
                shading_fill="FFFDF7",
                space_after=120,
            )
        )

    # 7. 附录与信源
    body_parts.append(_h2("7. 附录与信源"))
    src_rows: List[List[str]] = []
    for ev in ctx["evidences"]:
        rid = _register_link(ev.original_url)
        link_p = (
            _docx_p(_docx_hyperlink(rid, f"{ev.sku_name} ({ev.source_type})", size_half_pts=18), space_after=0)
            if rid
            else f"{ev.sku_name} ({ev.source_type})"
        )
        src_rows.append([ev.evidence_id, link_p, ev.published_at or "-", ev.captured_at])
    if src_rows:
        body_parts.append(
            _docx_table(["证据编号", "来源（可点击跳转）", "发布日期", "取证时间"], src_rows, [1300, 3900, 1600, 2400])
        )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<w:body>{"".join(body_parts)}'
        '<w:sectPr>'
        '<w:footerReference w:type="default" r:id="rIdFooter1"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="708" w:footer="708" w:gutter="0"/>'
        '</w:sectPr></w:body></w:document>'
    )
    footer_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        + _docx_p(
            _docx_run(
                f"SpecAudit-Agent · Run {run_id} · Plan v{plan_version} · Report v{report_version} · SHA {report_content_sha256[:12]}",
                color="64748B",
                size_half_pts=16,
            ),
            align="right",
            space_after=0,
        )
        + "</w:ftr>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        "</w:styles>"
    )

    doc_rels = [
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '<Relationship Id="rIdFooter1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
    ]
    if chart_png is not None:
        doc_rels.append(
            '<Relationship Id="rIdChart1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/chart1.png"/>'
        )
    for rid, url in ext_rels:
        doc_rels.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="{_xml_safe(url)}" TargetMode="External"/>'
        )

    out_path = env.resolve_path(output_rel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out_path, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdDoc" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            "</Relationships>",
        )
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/styles.xml", styles_xml)
        zf.writestr("word/footer1.xml", footer_xml)
        zf.writestr(
            "word/_rels/document.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(doc_rels)
            + "</Relationships>",
        )
        if chart_png is not None:
            zf.writestr("word/media/chart1.png", chart_png)
    return out_path
