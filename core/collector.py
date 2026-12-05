"""HTML snapshot collector, sanitizer, provenance banner injector, and idempotent ingestion."""

from __future__ import annotations

import hashlib
import html
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Callable, Dict, Literal, Optional, Tuple

from core.db import RunDatabase
from core.env import LocalIsolatedEnv
from core.schemas import EvidenceRecord

_STRIP_CONTENT_TAGS = {
    "script",
    "style",
    "noscript",
    "iframe",
    "object",
    "embed",
    "svg",
    "nav",
    "header",
    "footer",
    "aside",
}
_BLOCK_TAGS = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "section", "article"}
_VOID_TAGS = {"br", "hr", "img", "meta", "link", "input", "source", "wbr"}


class _SanitizingHTMLParser(HTMLParser):
    """Strip executable tags/event handlers and extract clean HTML + plain-text stream."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._html_parts: list[str] = []
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        lower = tag.lower()
        if lower in _STRIP_CONTENT_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        safe_attrs = []
        for k, v in attrs:
            kl = k.lower()
            if kl.startswith("on"):
                continue
            val = v or ""
            if kl in {"href", "src", "action"} and val.strip().lower().startswith("javascript:"):
                continue
            safe_attrs.append(f' {kl}="{html.escape(val, quote=True)}"')

        attr_str = "".join(safe_attrs)
        self._html_parts.append(f"<{lower}{attr_str}>")
        if lower == "br":
            self._text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _STRIP_CONTENT_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if lower not in _VOID_TAGS:
            self._html_parts.append(f"</{lower}>")
        if lower in _BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._html_parts.append(html.escape(data))
        self._text_parts.append(data)

    def get_outputs(self) -> Tuple[str, str]:
        clean_html = "".join(self._html_parts).strip()
        raw_text = "".join(self._text_parts)
        lines = [" ".join(line.split()) for line in raw_text.splitlines()]
        plain_text = "\n".join(line for line in lines if line)
        return clean_html, plain_text


def sanitize_html_and_extract_text(raw_html: str) -> Tuple[str, str]:
    """Remove scripts/styles/event handlers and return (sanitized_body_html, plain_text)."""
    parser = _SanitizingHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return parser.get_outputs()


def build_provenance_snapshot_html(
    evidence_id: str,
    original_url: str,
    captured_at: str,
    sha256: str,
    sanitized_body_html: str,
) -> str:
    """Wrap sanitized HTML with an immutable top provenance banner."""
    banner = (
        "<div data-specaudit-banner='true' "
        "style='background:#f3f4f6;color:#111827;padding:10px 14px;font-size:12px;"
        "font-family:monospace;border-bottom:2px solid #9ca3af;'>"
        f"<strong>SpecAudit 溯源快照</strong> | ID: {html.escape(evidence_id)} | "
        f"URL: {html.escape(original_url)} | 抓取时间: {html.escape(captured_at)} | "
        f"SHA-256: {html.escape(sha256[:16])}..."
        "</div>"
    )
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>Snapshot {html.escape(evidence_id)}</title></head><body>"
        f"{banner}<main data-specaudit-content='true'>{sanitized_body_html}</main>"
        "</body></html>"
    )


def ingest_html_snapshot(
    env: LocalIsolatedEnv,
    db: RunDatabase,
    *,
    evidence_id: str,
    raw_html: str,
    source_type: Literal[
        "official_spec",
        "lab_test",
        "ecommerce_review",
        "community_post",
        "internal_doc",
    ],
    sku_name: str,
    original_url: str,
    sensitivity: Literal["public", "licensed", "internal_only"],
    region: str = "CN",
    channel: str = "official_store",
    price_type: Optional[Literal["launch", "regular", "promo"]] = None,
    product_version: Optional[str] = None,
    published_at: Optional[str] = None,
    captured_at: Optional[str] = None,
    capture_status: Literal["complete", "partial", "failed"] = "complete",
) -> Tuple[EvidenceRecord, bool]:
    """Sanitize, fingerprint, and idempotently ingest an HTML snapshot into the isolated run.

    Returns ``(record, created_new)`` where ``created_new`` is False if an identical
    evidence_id + sha256 already exists in RunDatabase (preventing duplicate ingestion on resume).
    """
    sanitized_body, plain_text = sanitize_html_and_extract_text(raw_html)
    sha256 = hashlib.sha256(plain_text.encode("utf-8")).hexdigest()

    existing = db.get_evidence(evidence_id)
    if existing is not None and existing.sha256 == sha256:
        return existing, False

    ts = captured_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    wrapped_html = build_provenance_snapshot_html(
        evidence_id=evidence_id,
        original_url=original_url,
        captured_at=ts,
        sha256=sha256,
        sanitized_body_html=sanitized_body,
    )
    paths = env.save_snapshot_pair(evidence_id, wrapped_html, plain_text)
    record = EvidenceRecord(
        evidence_id=evidence_id,
        source_type=source_type,
        sku_name=sku_name,
        product_version=product_version,
        region=region,
        channel=channel,
        price_type=price_type,
        published_at=published_at,
        captured_at=ts,
        original_url=original_url,
        sha256=paths["sha256"],
        snapshot_html_path=paths["snapshot_html_path"],
        plain_text_path=paths["plain_text_path"],
        sensitivity=sensitivity,
        capture_status=capture_status,
    )
    db.save_evidence(record)
    return record, True


def collect_target(
    env: LocalIsolatedEnv,
    db: RunDatabase,
    target: Dict[str, object],
    fetcher: Optional[Callable[[str], str]] = None,
) -> Tuple[EvidenceRecord, bool]:
    """Collect a single planned source target via fixture HTML or pluggable fetcher.

    Handles fetch failures gracefully by recording ``capture_status='failed'`` instead of crashing.
    """
    evidence_id = str(target["evidence_id"])
    original_url = str(target["original_url"])
    raw_html = target.get("raw_html")
    capture_status: Literal["complete", "partial", "failed"] = target.get(  # type: ignore[assignment]
        "capture_status", "complete"
    )

    if raw_html is None:
        if fetcher is None:
            raw_html = ""
            capture_status = "failed"
        else:
            try:
                raw_html = fetcher(original_url)
            except Exception as exc:  # pragma: no cover - defensive live fetch guard
                raw_html = f"<p>CAPTURE_FAILED: {html.escape(type(exc).__name__)}</p>"
                capture_status = "failed"

    return ingest_html_snapshot(
        env,
        db,
        evidence_id=evidence_id,
        raw_html=str(raw_html),
        source_type=target["source_type"],  # type: ignore[arg-type]
        sku_name=str(target["sku_name"]),
        original_url=original_url,
        sensitivity=target["sensitivity"],  # type: ignore[arg-type]
        region=str(target.get("region", "CN")),
        channel=str(target.get("channel", "official_store")),
        price_type=target.get("price_type"),  # type: ignore[arg-type]
        product_version=target.get("product_version"),  # type: ignore[arg-type]
        published_at=target.get("published_at"),  # type: ignore[arg-type]
        captured_at=target.get("captured_at"),  # type: ignore[arg-type]
        capture_status=capture_status,
    )


_ISOLATED_WORKER_SCRIPT = """\
import hashlib, html, json, os, pathlib, re
from datetime import datetime, timezone
from html.parser import HTMLParser

STRIP_TAGS = {
    "script",
    "style",
    "noscript",
    "iframe",
    "object",
    "embed",
    "svg",
    "nav",
    "header",
    "footer",
    "aside",
}
BLOCK_TAGS = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "section", "article"}
VOID_TAGS = {"br", "hr", "img", "meta", "link", "input", "source", "wbr"}

class _Sanitizer(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.h = []
        self.t = []
    def handle_starttag(self, tag, attrs):
        l = tag.lower()
        if l in STRIP_TAGS:
            self.skip += 1
            return
        if self.skip:
            return
        sa = []
        for k, v in attrs:
            kl = k.lower()
            if kl.startswith("on"):
                continue
            val = v or ""
            if kl in {"href", "src", "action"} and val.strip().lower().startswith("javascript:"):
                continue
            sa.append(f' {kl}="{html.escape(val, quote=True)}"')
        self.h.append(f"<{l}{''.join(sa)}>")
        if l == "br":
            self.t.append("\\n")
    def handle_endtag(self, tag):
        l = tag.lower()
        if l in STRIP_TAGS:
            if self.skip > 0:
                self.skip -= 1
            return
        if self.skip:
            return
        if l not in VOID_TAGS:
            self.h.append(f"</{l}>")
        if l in BLOCK_TAGS:
            self.t.append("\\n")
    def handle_data(self, data):
        if self.skip:
            return
        self.h.append(html.escape(data))
        self.t.append(data)

def _parse_specs(text: str) -> dict:
    pm = re.search(r"(?:首发价|售价|价格|定价)\\s*(?:为)?\\s*(\\d{3,5}(?:\\.\\d+)?)\\s*(?:元|CNY)", text)
    rs = re.search(r"(\\d{1,2})\\s*(?:GB)?\\s*\\+\\s*(\\d{2,4})\\s*(GB|TB|G|T)", text, re.I)
    bm = re.search(r"(\\d{4,5})\\s*mAh", text, re.I)
    cm = re.search(r"(\\d{2,3})\\s*W(?:快充|有线|充电)?", text)
    rm = re.search(r"(\\d{2,3})\\s*Hz", text, re.I)
    ltpo = None
    if re.search(r"不支持\\s*LTPO|无\\s*LTPO|LTPS", text, re.I):
        ltpo = False
    elif re.search(r"LTPO", text, re.I):
        ltpo = True
    ram_gb, storage_gb = None, None
    if rs:
        ram_gb = int(rs.group(1))
        raw_s = int(rs.group(2))
        storage_gb = raw_s * 1024 if rs.group(3).upper().startswith("T") else raw_s
    return {
        "price_cny": float(pm.group(1)) if pm else None,
        "ram_gb": ram_gb,
        "storage_gb": storage_gb,
        "battery_mah": int(bm.group(1)) if bm else None,
        "charging_w": int(cm.group(1)) if cm else None,
        "display_refresh_hz": int(rm.group(1)) if rm else None,
        "supports_ltpo": ltpo,
    }

ws = pathlib.Path.cwd()
batch_in = json.loads((ws / "worksheets/_collect_batch_in.json").read_text(encoding="utf-8"))

# Verify whether host parent directory outside workspace is blocked by the sandbox/container.
parent_dir_blocked = False
probe_path = batch_in.get("host_probe_path")
if probe_path:
    try:
        pathlib.Path(probe_path).read_text(encoding="utf-8")
    except Exception:
        parent_dir_blocked = True
else:
    try:
        os.listdir(ws.parent)
    except Exception:
        parent_dir_blocked = True

items_out = []
for item in batch_in["targets"]:
    ev_id = str(item["evidence_id"])
    raw_html = item.get("raw_html")
    if raw_html is None:
        from urllib import request, parse
        class NoRedirect(request.HTTPRedirectHandler):
            def redirect_request(self, *args):
                return None
        url = str(item["original_url"])
        try:
            if parse.urlparse(url).scheme not in ("http", "https"):
                raise ValueError("Unsupported source scheme")
            with request.build_opener(NoRedirect).open(url, timeout=5) as response:
                raw_html = response.read().decode(response.headers.get_content_charset() or "utf-8")
        except Exception:
            raw_html = ""
            item["capture_status"] = "failed"
    p = _Sanitizer()
    p.feed(raw_html)
    p.close()
    clean_body = "".join(p.h).strip()
    lines = [" ".join(ln.split()) for ln in "".join(p.t).splitlines()]
    plain_text = "\\n".join(ln for ln in lines if ln)
    sha = hashlib.sha256(plain_text.encode("utf-8")).hexdigest()
    ts = item.get("captured_at") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = str(item["original_url"])
    banner = (
        "<div data-specaudit-banner='true' style='background:#f3f4f6;padding:10px;font-size:12px;'>"
        f"<strong>SpecAudit 溯源快照</strong> | ID: {html.escape(ev_id)} | URL: {html.escape(url)} | "
        f"抓取时间: {html.escape(ts)} | SHA-256: {sha[:16]}...</div>"
    )
    wrapped = f"<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'></head><body>{banner}<main>{clean_body}</main></body></html>"
    html_rel = f"snapshots/{ev_id}.html"
    txt_rel = f"plaintext/{ev_id}.txt"
    (ws / html_rel).write_text(wrapped, encoding="utf-8")
    (ws / txt_rel).write_text(plain_text, encoding="utf-8")
    specs = _parse_specs(plain_text) if item["source_type"] == "official_spec" and plain_text.strip() else {}
    items_out.append({
        "evidence_id": ev_id,
        "source_type": item["source_type"],
        "sku_name": str(item["sku_name"]),
        "product_version": item.get("product_version"),
        "region": str(item.get("region", "CN")),
        "channel": str(item.get("channel", "official_store")),
        "price_type": item.get("price_type"),
        "published_at": item.get("published_at"),
        "captured_at": ts,
        "original_url": url,
        "sha256": sha,
        "snapshot_html_path": html_rel,
        "plain_text_path": txt_rel,
        "sensitivity": item["sensitivity"],
        "capture_status": item.get("capture_status", "complete"),
        "has_nonempty_text": bool(plain_text.strip()),
        "parsed_specs": specs,
    })

out = {
    "worker_cwd": str(ws),
    "worker_pid": os.getpid(),
    "parent_dir_blocked": parent_dir_blocked,
    "items": items_out,
}
(ws / "worksheets/_collect_batch_out.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
)
"""


def collect_and_parse_isolated(
    env: LocalIsolatedEnv,
    db: RunDatabase,
    targets: list[Dict[str, object]],
    *,
    fetcher: Optional[Callable[[str], str]] = None,
    host_probe_path: Optional[str] = None,
) -> Tuple[list[Tuple[EvidenceRecord, Dict[str, object], Dict[str, object]]], Dict[str, object]]:
    """Execute HTML sanitization, snapshot writing, and spec extraction inside ``env``'s
    isolated Python runtime (ProcessSandboxEnv or ContainerSandboxEnv), detached from host dirs."""
    import json

    # Host callbacks belong to the local backend. Isolated workers consume staged
    # snapshots or acquire the authorized HTTP source within their own runtime.
    prepared = targets

    batch_id = hashlib.sha256(
        json.dumps([str(t.get("evidence_id")) for t in prepared]).encode("utf-8")
    ).hexdigest()[:8]
    in_rel = "worksheets/_collect_batch_in.json"
    worker_rel = f"worksheets/_collect_worker_{batch_id}.py"
    out_rel = "worksheets/_collect_batch_out.json"

    env.write_text(
        in_rel,
        json.dumps({"targets": prepared, "host_probe_path": host_probe_path}, ensure_ascii=False),
    )
    env.write_text(worker_rel, _ISOLATED_WORKER_SCRIPT)

    proc = env.run_isolated_python(worker_rel)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Isolated collection/parsing worker failed in {env.backend_kind} "
            f"(exit={proc.returncode}): {proc.stderr}"
        )

    worker_out = json.loads(env.read_text(out_rel))
    raw_items = worker_out["items"]
    if len(raw_items) != len(prepared):
        raise ValueError("Isolated collection returned a different number of items than requested")
    results: list[Tuple[EvidenceRecord, Dict[str, object], Dict[str, object]]] = []
    for raw_item, orig_target in zip(raw_items, prepared, strict=True):
        parsed_specs = dict(raw_item.pop("parsed_specs", {}))
        has_text = bool(raw_item.pop("has_nonempty_text", False))
        if not has_text:
            raw_item["capture_status"] = "failed"
        rec = EvidenceRecord.model_validate(raw_item)
        existing = db.get_evidence(rec.evidence_id)
        if existing is None or existing.sha256 != rec.sha256 or existing.capture_status != rec.capture_status:
            db.save_evidence(rec)
        results.append((rec, parsed_specs, orig_target))

    meta = {
        "backend_kind": env.backend_kind,
        "worker_cwd": worker_out["worker_cwd"],
        "worker_pid": worker_out["worker_pid"],
        "parent_dir_blocked": worker_out["parent_dir_blocked"],
    }
    return results, meta
