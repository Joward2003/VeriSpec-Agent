"""Authoritative domain registry and candidate source search."""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import yaml

from core.llm import StructuredLLMClient, load_dotenv_file
from core.prompts import PromptRegistry
from core.schemas import AuthoritativeSourceHit

DEFAULT_SOURCES_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "authoritative_sources.yaml"

_HTML_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>[\s\S]*?</\1>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def extract_domain(url: str) -> str:
    """Extract normalized lowercase hostname without port."""
    try:
        parsed = urlparse((url or "").strip())
        if parsed.scheme not in {"https", "http"} or parsed.username is not None:
            return ""
        return parsed.hostname or ""
    except ValueError:
        return ""


def _domain_matches(host: str, allowed_domain: str) -> bool:
    allowed = allowed_domain.lower().lstrip(".")
    return host == allowed or host.endswith(f".{allowed}")


class AuthoritativeSourceRegistry:
    """Enforces domain tier allowlists and holds offline authoritative snapshots."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else DEFAULT_SOURCES_CONFIG_PATH
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        self.tiers: Dict[str, Dict[str, Any]] = dict(raw.get("tiers") or {})
        self.blocked_patterns: List[str] = [str(p).lower() for p in (raw.get("blocked_patterns") or [])]
        self.offline_fixtures: Dict[str, List[Dict[str, Any]]] = dict(raw.get("offline_authoritative_fixtures") or {})

    def all_allowed_domains(self) -> List[str]:
        """Return deduplicated list of allowed authoritative domains."""
        domains: List[str] = []
        for tier_cfg in self.tiers.values():
            for d in tier_cfg.get("domains") or []:
                ds = str(d).lower()
                if ds not in domains:
                    domains.append(ds)
        return domains

    def classify_domain(self, url: str) -> Optional[Tuple[str, float]]:
        """Return ``(tier_name, trust_score)`` if ``url`` is allowlisted and not blocked, else None."""
        raw_url = (url or "").strip()
        if not raw_url:
            return None
        lowered_url = raw_url.lower()
        if any(pat in lowered_url for pat in self.blocked_patterns):
            return None
        host = extract_domain(raw_url)
        if not host:
            return None
        for tier_name, tier_cfg in self.tiers.items():
            domains = [str(d).lower() for d in (tier_cfg.get("domains") or [])]
            if any(_domain_matches(host, allowed) for allowed in domains):
                return str(tier_name), float(tier_cfg.get("trust_score", 0.8))
        return None

    def get_offline_fixtures(self, sku_name: str) -> List[Dict[str, Any]]:
        """Look up offline authoritative fixtures by exact or case-insensitive SKU name."""
        if sku_name in self.offline_fixtures:
            return list(self.offline_fixtures[sku_name])
        target = (sku_name or "").strip().lower()
        for key, items in self.offline_fixtures.items():
            if key.strip().lower() == target:
                return list(items)
        return []


def _infer_source_type(url: str, title: str, explicit: Optional[str] = None) -> str:
    if explicit in {"spec", "price", "review"}:
        return explicit
    combined = f"{url} {title}".lower()
    if any(tok in combined for tok in ("item.jd.com", "detail.tmall.com", "价格", "首发价", "报价", "price")):
        return "price"
    if any(tok in combined for tok in ("review", "ithome", "notebookcheck", "gsmarena", "评测", "口碑", "反馈")):
        return "review"
    return "spec"


class AuthoritativeSourceSearcher:
    """Discovers and allowlist-filters authoritative candidate sources via live APIs or offline fixtures."""

    def __init__(
        self,
        registry: Optional[AuthoritativeSourceRegistry] = None,
        *,
        llm_client: Optional[StructuredLLMClient] = None,
        prompt_registry: Optional[PromptRegistry] = None,
        transport: Optional[httpx.BaseTransport] = None,
        search_provider: Optional[str] = None,
        tavily_api_key: Optional[str] = None,
        serper_api_key: Optional[str] = None,
        deepseek_api_key: Optional[str] = None,
        deepseek_base_url: Optional[str] = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        load_dotenv_file()
        self.registry = registry or AuthoritativeSourceRegistry()
        self.llm_client = llm_client or StructuredLLMClient()
        self.prompt_registry = prompt_registry or PromptRegistry()
        self.transport = transport
        self.search_provider = (search_provider or os.getenv("SPECAUDIT_SEARCH_PROVIDER") or "auto").strip().lower()
        self.tavily_api_key = (tavily_api_key if tavily_api_key is not None else os.getenv("TAVILY_API_KEY", "")).strip()
        self.serper_api_key = (serper_api_key if serper_api_key is not None else os.getenv("SERPER_API_KEY", "")).strip()
        self.deepseek_api_key = (deepseek_api_key if deepseek_api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")).strip()
        self.deepseek_base_url = (deepseek_base_url or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
        self.timeout_seconds = timeout_seconds

    def resolve_provider(self) -> str:
        """Return active search mode: ``deepseek``, ``tavily``, ``serper``, or ``offline_fixtures``."""
        if self.search_provider == "deepseek" and self.deepseek_api_key:
            return "deepseek"
        if self.search_provider == "tavily" and self.tavily_api_key:
            return "tavily"
        if self.search_provider == "serper" and self.serper_api_key:
            return "serper"
        if self.search_provider == "offline":
            return "offline_fixtures"
        if self.deepseek_api_key:
            return "deepseek"
        if self.tavily_api_key:
            return "tavily"
        if self.serper_api_key:
            return "serper"
        return "offline_fixtures"

    def filter_authoritative_hits(self, hits: List[AuthoritativeSourceHit]) -> List[AuthoritativeSourceHit]:
        """Strictly keep only hits whose domain passes the authoritative allowlist."""
        kept: List[AuthoritativeSourceHit] = []
        seen_urls: set[str] = set()
        for hit in hits:
            classified = self.registry.classify_domain(hit.url)
            if not classified:
                continue
            if hit.url in seen_urls:
                continue
            seen_urls.add(hit.url)
            tier, trust = classified
            kept.append(
                hit.model_copy(
                    update={
                        "domain": extract_domain(hit.url),
                        "tier": tier,
                        "trust_score": trust,
                    }
                )
            )
        return kept

    def _plan_queries(self, candidate_skus: List[str], rewritten_prompt: str) -> List[Dict[str, str]]:
        if self.llm_client.active_provider is not None:
            try:
                tpl = self.prompt_registry.get("search_query_planner")
                sys_p, user_p = tpl.render(
                    {
                        "rewritten_prompt": rewritten_prompt,
                        "candidate_skus_json": json.dumps(candidate_skus, ensure_ascii=False),
                        "allowed_domains_json": json.dumps(self.registry.all_allowed_domains(), ensure_ascii=False),
                    }
                )
                resp = self.llm_client.complete_json(system_prompt=sys_p, user_prompt=user_p, tools=None)
                queries = resp.get("queries")
                if isinstance(queries, list) and queries:
                    return [
                        {
                            "sku_name": str(q.get("sku_name", "")),
                            "source_type": str(q.get("source_type", "spec")),
                            "query": str(q.get("query", "")),
                        }
                        for q in queries
                        if isinstance(q, dict) and q.get("sku_name") and q.get("query")
                    ]
            except Exception:
                pass

        planned: List[Dict[str, str]] = []
        for sku in candidate_skus:
            planned.append({"sku_name": sku, "source_type": "spec", "query": f"{sku} 官方 参数 规格"})
            planned.append({"sku_name": sku, "source_type": "price", "query": f"{sku} 京东自营 官方首发价"})
            planned.append({"sku_name": sku, "source_type": "review", "query": f"{sku} 实测 口碑 重负载 续航"})
        return planned

    def _build_http_client(self) -> httpx.Client:
        kwargs: Dict[str, Any] = {"timeout": self.timeout_seconds}
        if self.transport is not None:
            kwargs["transport"] = self.transport
        return httpx.Client(**kwargs)

    def _make_hit(
        self,
        *,
        sku_name: str,
        source_type: str,
        url: str,
        title: str,
        published_at: str,
        snippet: str,
        snapshot_text: Optional[str],
    ) -> Optional[AuthoritativeSourceHit]:
        classified = self.registry.classify_domain(url)
        if not classified:
            return None
        tier, trust = classified
        resolved_title = title or url
        inferred_type = _infer_source_type(url, resolved_title, explicit=source_type)
        channel = (
            "jd_self_operated"
            if "jd.com" in url.lower()
            else ("jd_mall" if inferred_type == "review" else "official")
        )
        return AuthoritativeSourceHit(
            sku_name=sku_name,
            source_type=inferred_type,  # type: ignore[arg-type]
            title=resolved_title,
            url=url,
            domain=extract_domain(url),
            tier=tier,
            trust_score=trust,
            published_at=published_at,
            snippet=snippet,
            channel=channel,
            price_type="launch_msrp",
            snapshot_text=snapshot_text or None,
        )

    def _search_deepseek(
        self,
        sku_name: str,
        source_type: str,
        query: str,
        *,
        ori_question: str = "",
    ) -> List[AuthoritativeSourceHit]:
        endpoint = f"{self.deepseek_base_url.rstrip('/')}/v1/tools/search"
        payload: Dict[str, Any] = {
            "query": query.strip()[:128],
            "count": 6,
            "need_content": True,
        }
        if ori_question.strip():
            payload["ori_question"] = ori_question.strip()[:128]
        headers = {
            "Authorization": f"Bearer {self.deepseek_api_key}",
            "Content-Type": "application/json",
        }
        with self._build_http_client() as client:
            resp = client.post(endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        hits: List[AuthoritativeSourceHit] = []
        for item in data.get("results") or []:
            content = str(item.get("content") or "")
            summary = str(item.get("summary") or "")
            snippet = str(item.get("snippet") or "")
            hit = self._make_hit(
                sku_name=sku_name,
                source_type=source_type,
                url=str(item.get("url") or ""),
                title=str(item.get("title") or ""),
                published_at=str(item.get("published_at") or item.get("date") or ""),
                snippet=(snippet or summary)[:500],
                snapshot_text=content or summary or snippet,
            )
            if hit is not None:
                hits.append(hit)
        return hits

    def _search_tavily(self, sku_name: str, source_type: str, query: str) -> List[AuthoritativeSourceHit]:
        payload = {
            "api_key": self.tavily_api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": 5,
            "include_domains": self.registry.all_allowed_domains(),
        }
        with self._build_http_client() as client:
            resp = client.post("https://api.tavily.com/search", json=payload)
            resp.raise_for_status()
            data = resp.json()
        hits: List[AuthoritativeSourceHit] = []
        for item in data.get("results") or []:
            raw_content = str(item.get("content") or "")
            hit = self._make_hit(
                sku_name=sku_name,
                source_type=source_type,
                url=str(item.get("url") or ""),
                title=str(item.get("title") or ""),
                published_at=str(item.get("published_date") or ""),
                snippet=raw_content,
                snapshot_text=raw_content,
            )
            if hit is not None:
                hits.append(hit)
        return hits

    def _search_serper(self, sku_name: str, source_type: str, query: str) -> List[AuthoritativeSourceHit]:
        with self._build_http_client() as client:
            resp = client.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": self.serper_api_key, "Content-Type": "application/json"},
                json={"q": query, "num": 6},
            )
            resp.raise_for_status()
            data = resp.json()
        hits: List[AuthoritativeSourceHit] = []
        for item in data.get("organic") or []:
            snippet = str(item.get("snippet") or "")
            hit = self._make_hit(
                sku_name=sku_name,
                source_type=source_type,
                url=str(item.get("link") or ""),
                title=str(item.get("title") or ""),
                published_at=str(item.get("date") or ""),
                snippet=snippet,
                snapshot_text=snippet,
            )
            if hit is not None:
                hits.append(hit)
        return hits

    def search(
        self,
        candidate_skus: List[str],
        *,
        rewritten_prompt: str = "",
    ) -> List[AuthoritativeSourceHit]:
        """Discover candidate sources for ``candidate_skus``, filtering strictly to authoritative domains."""
        provider = self.resolve_provider()
        collected: List[AuthoritativeSourceHit] = []

        if provider in {"deepseek", "tavily", "serper"}:
            queries = self._plan_queries(candidate_skus, rewritten_prompt)
            for q in queries:
                try:
                    if provider == "deepseek":
                        collected.extend(
                            self._search_deepseek(
                                q["sku_name"],
                                q["source_type"],
                                q["query"],
                                ori_question=rewritten_prompt,
                            )
                        )
                    elif provider == "tavily":
                        collected.extend(self._search_tavily(q["sku_name"], q["source_type"], q["query"]))
                    else:
                        collected.extend(self._search_serper(q["sku_name"], q["source_type"], q["query"]))
                except Exception:
                    continue

        # Backfill missing SKUs from authoritative offline fixtures so offline/partial queries remain grounded.
        covered_skus = {h.sku_name.lower() for h in collected}
        for sku in candidate_skus:
            if sku.lower() in covered_skus:
                continue
            for fx in self.registry.get_offline_fixtures(sku):
                url = str(fx.get("url") or "")
                classified = self.registry.classify_domain(url)
                if not classified:
                    continue
                tier, trust = classified
                collected.append(
                    AuthoritativeSourceHit(
                        sku_name=sku,
                        source_type=fx["source_type"],
                        title=str(fx.get("title") or url),
                        url=url,
                        domain=extract_domain(url),
                        tier=tier,
                        trust_score=trust,
                        published_at=str(fx.get("published_at") or ""),
                        snippet=str(fx.get("snapshot_text") or "")[:200],
                        channel=str(fx.get("channel") or "official"),
                        price_type=str(fx.get("price_type") or "launch_msrp"),
                        sensitivity=fx.get("sensitivity", "public"),
                        snapshot_text=fx.get("snapshot_text"),
                        voc_entries=list(fx.get("voc_entries") or []),
                    )
                )

        return self.filter_authoritative_hits(collected)

    @staticmethod
    def to_source_targets(hits: List[AuthoritativeSourceHit]) -> List[Dict[str, Any]]:
        """Convert AuthoritativeSourceHit objects to collector-ready ``source_targets`` dicts."""
        targets: List[Dict[str, Any]] = []
        for idx, h in enumerate(hits, start=1):
            evidence_id = f"src_{idx:03d}"
            collector_source_type = (
                "ecommerce_review" if h.source_type == "review" else "official_spec"
            )
            collector_channel = (
                "official_store"
                if h.channel in ("official", "official_store", "jd_self_operated")
                else h.channel
            )
            collector_price_type = (
                "launch"
                if h.price_type in ("launch", "launch_msrp")
                else (h.price_type if h.price_type in ("regular", "promo") else None)
            )
            target: Dict[str, Any] = {
                "evidence_id": evidence_id,
                "sku_name": h.sku_name,
                "source_type": collector_source_type,
                "logical_source_type": h.source_type,
                "original_url": h.url,
                "title": h.title,
                "domain": h.domain,
                "tier": h.tier,
                "channel": collector_channel,
                "price_type": collector_price_type,
                "published_at": h.published_at or None,
                "sensitivity": h.sensitivity,
            }
            if h.snapshot_text is not None:
                lines = [ln.strip() for ln in h.snapshot_text.splitlines() if ln.strip()]
                paragraphs = "".join(f"<p>{html.escape(ln)}</p>" for ln in lines)
                target["raw_html"] = f"<article><h1>{html.escape(h.title)}</h1>{paragraphs}</article>"
            if h.voc_entries:
                target["voc_entries"] = h.voc_entries
            targets.append(target)
        return targets


def http_html_fetcher(
    url: str,
    *,
    registry: Optional[AuthoritativeSourceRegistry] = None,
    transport: Optional[httpx.BaseTransport] = None,
    timeout_seconds: float = 15.0,
) -> str:
    """Fetch an allowlisted authoritative URL over HTTP and return clean plain text."""
    reg = registry or AuthoritativeSourceRegistry()
    if reg.classify_domain(url) is None:
        raise PermissionError(f"Blocked non-authoritative fetch URL: {url}")
    kwargs: Dict[str, Any] = {"timeout": timeout_seconds, "follow_redirects": True}
    if transport is not None:
        kwargs["transport"] = transport
    with httpx.Client(**kwargs) as client:
        resp = client.get(url, headers={"User-Agent": "SpecAudit-Agent/2.1 (+authoritative-collector)"})
        resp.raise_for_status()
        text = resp.text
    without_scripts = _HTML_SCRIPT_STYLE_RE.sub(" ", text)
    plain = _HTML_TAG_RE.sub(" ", without_scripts)
    plain = html.unescape(plain)
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*\n+", "\n", plain)).strip()
