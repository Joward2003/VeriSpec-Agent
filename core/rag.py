"""Hybrid BM25 + vector VOC retrieval, deduplicated denominator stats, and counterexample search."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from core.db import RunDatabase
from core.env import EnvironmentBackend

_NEGATIVE_HINTS = (
    "发热",
    "发烫",
    "烫手",
    "掉帧",
    "卡顿",
    "降频",
    "续航崩",
    "虚标",
    "断流",
    "信号差",
    "翻车",
    "模糊",
    "糊片",
)
_POSITIVE_HINTS = (
    "流畅",
    "稳帧",
    "稳定",
    "不烫",
    "不热",
    "温控好",
    "凉快",
    "满帧",
    "清晰",
    "给力",
    "正常",
)


class ReviewChunk(BaseModel):
    """Single deduplicated review/post chunk stored in the run-isolated VOC index."""

    chunk_id: str
    evidence_id: str
    sku_name: str
    source_type: str
    platform: str = "ecommerce"
    published_at: Optional[str] = None
    sensitivity: str = "public"
    author_id: Optional[str] = None
    text: str
    sentiment_hint: str = "neutral"
    dedup_key: str


class VocSearchHit(BaseModel):
    """Scored hybrid retrieval hit."""

    chunk: ReviewChunk
    bm25_score: float
    vector_score: float
    hybrid_score: float


class VocDenominatorStats(BaseModel):
    """Explicit sample denominator & hit counts for VOC mention-rate computation."""

    raw_total: int
    deduped_valid_total: int
    dedup_rule: str
    matched_count: int
    platform: str
    window: str
    matched_evidence_ids: List[str] = Field(default_factory=list)


def tokenize_bilingual(text: str) -> List[str]:
    """Tokenize mixed Chinese + English/numeric text into word tokens and CJK unigrams/bigrams."""
    low = text.lower()
    tokens: List[str] = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)?", low)
    for run in re.findall(r"[\u4e00-\u9fff]+", low):
        tokens.extend(list(run))
        for idx in range(len(run) - 1):
            tokens.append(run[idx : idx + 2])
    return tokens


def _infer_sentiment(text: str) -> str:
    has_neg = any(k in text for k in _NEGATIVE_HINTS)
    has_pos = any(k in text for k in _POSITIVE_HINTS)
    if has_neg and not has_pos:
        return "negative"
    if has_pos and not has_neg:
        return "positive"
    return "neutral"


def _cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a) & set(vec_b)
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class LocalHybridVocIndex:
    """Run-isolated hybrid BM25 + vector index persisted under ``db/voc_index.json``."""

    INDEX_REL_PATH = "db/voc_index.json"

    def __init__(
        self,
        env: EnvironmentBackend,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
    ) -> None:
        self.env = env
        self.embed_fn = embed_fn
        self._chunks: List[ReviewChunk] = []
        self._load()

    def _load(self) -> None:
        path = self.env.resolve_path(self.INDEX_REL_PATH)
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            self._chunks = [ReviewChunk.model_validate(item) for item in raw]

    def _save(self) -> None:
        payload = [c.model_dump() for c in self._chunks]
        self.env.write_text(
            self.INDEX_REL_PATH, json.dumps(payload, ensure_ascii=False, indent=2)
        )

    @property
    def chunks(self) -> List[ReviewChunk]:
        return list(self._chunks)

    def index_evidence_records(
        self,
        db: RunDatabase,
        *,
        source_types: Sequence[str] = ("ecommerce_review", "community_post"),
        default_platform: str = "ecommerce",
    ) -> List[ReviewChunk]:
        """Slice usable review/community snapshots into chunks and persist the run index."""
        records = db.list_evidence(exclude_internal=False)
        built: List[ReviewChunk] = []
        for rec in records:
            if rec.source_type not in source_types or rec.capture_status == "failed":
                continue
            try:
                plain_text = self.env.read_text(rec.plain_text_path)
            except FileNotFoundError:
                continue

            platform = rec.channel or default_platform
            for line_idx, raw_line in enumerate(plain_text.splitlines()):
                line = " ".join(raw_line.split())
                if not line:
                    continue
                author_id: Optional[str] = None
                content = line
                # Optional structured prefix: "[author:u123] review body..."
                author_match = re.match(r"^\[author:([^\]]+)\]\s*(.+)$", line)
                if author_match:
                    author_id = author_match.group(1).strip()
                    content = author_match.group(2).strip()

                norm_content = re.sub(r"\s+", " ", content.lower()).strip()
                dedup_key = (
                    f"{rec.sku_name}|{author_id}|{norm_content}"
                    if author_id
                    else f"{rec.sku_name}|{norm_content}"
                )
                built.append(
                    ReviewChunk(
                        chunk_id=f"{rec.evidence_id}_c{line_idx}",
                        evidence_id=rec.evidence_id,
                        sku_name=rec.sku_name,
                        source_type=rec.source_type,
                        platform=platform,
                        published_at=rec.published_at,
                        sensitivity=rec.sensitivity,
                        author_id=author_id,
                        text=content,
                        sentiment_hint=_infer_sentiment(content),
                        dedup_key=dedup_key,
                    )
                )

        self._chunks = built
        self._save()
        return list(self._chunks)

    def _filter_chunks(
        self,
        *,
        sku_names: Optional[Iterable[str]] = None,
        evidence_ids: Optional[Iterable[str]] = None,
        source_types: Optional[Iterable[str]] = None,
        platforms: Optional[Iterable[str]] = None,
        published_after: Optional[str] = None,
        published_before: Optional[str] = None,
        allowed_sensitivities: Optional[Iterable[str]] = None,
        sentiment_filter: Optional[str] = None,
        deduplicate: bool = True,
    ) -> Tuple[int, List[ReviewChunk]]:
        sku_set = set(sku_names) if sku_names is not None else None
        ev_set = set(evidence_ids) if evidence_ids is not None else None
        src_set = set(source_types) if source_types is not None else None
        plat_set = set(platforms) if platforms is not None else None
        sens_set = set(allowed_sensitivities) if allowed_sensitivities is not None else None

        scoped: List[ReviewChunk] = []
        for ch in self._chunks:
            if sku_set is not None and ch.sku_name not in sku_set:
                continue
            if ev_set is not None and ch.evidence_id not in ev_set:
                continue
            if src_set is not None and ch.source_type not in src_set:
                continue
            if plat_set is not None and ch.platform not in plat_set:
                continue
            if sens_set is not None and ch.sensitivity not in sens_set:
                continue
            if published_after and (not ch.published_at or ch.published_at < published_after):
                continue
            if published_before and (not ch.published_at or (ch.published_at[:10] if len(published_before) == 10 else ch.published_at) > published_before):
                continue
            if sentiment_filter and ch.sentiment_hint != sentiment_filter:
                continue
            scoped.append(ch)

        raw_total = len(scoped)
        if not deduplicate:
            return raw_total, scoped

        deduped: List[ReviewChunk] = []
        seen_keys: set[str] = set()
        for ch in scoped:
            if ch.dedup_key not in seen_keys:
                seen_keys.add(ch.dedup_key)
                deduped.append(ch)
        return raw_total, deduped

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        sku_names: Optional[Iterable[str]] = None,
        evidence_ids: Optional[Iterable[str]] = None,
        source_types: Optional[Iterable[str]] = None,
        platforms: Optional[Iterable[str]] = None,
        published_after: Optional[str] = None,
        published_before: Optional[str] = None,
        allowed_sensitivities: Optional[Iterable[str]] = None,
        sentiment_filter: Optional[str] = None,
        deduplicate: bool = True,
    ) -> List[VocSearchHit]:
        """Hybrid BM25 + TF-IDF cosine retrieval with strict metadata filtering."""
        _, candidates = self._filter_chunks(
            sku_names=sku_names,
            evidence_ids=evidence_ids,
            source_types=source_types,
            platforms=platforms,
            published_after=published_after,
            published_before=published_before,
            allowed_sensitivities=allowed_sensitivities,
            sentiment_filter=sentiment_filter,
            deduplicate=deduplicate,
        )
        if not candidates or not query.strip():
            return []

        query_tokens = tokenize_bilingual(query)
        if not query_tokens:
            return []

        doc_tokens = [tokenize_bilingual(ch.text) for ch in candidates]
        n_docs = len(candidates)
        avg_dl = sum(len(dt) for dt in doc_tokens) / n_docs if n_docs else 1.0

        # Document frequencies across filtered corpus
        df: Counter[str] = Counter()
        for dt in doc_tokens:
            for tok in set(dt):
                df[tok] += 1

        k1 = 1.5
        b = 0.75
        bm25_scores: List[float] = []
        for dt in doc_tokens:
            tf = Counter(dt)
            dl = len(dt) or 1
            score = 0.0
            for qt in set(query_tokens):
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            bm25_scores.append(score)

        # Vector similarity: pluggable dense embedder or deterministic TF-IDF sparse vectors
        if self.embed_fn is not None:
            q_vec_list = self.embed_fn(query)
            q_map = {str(i): v for i, v in enumerate(q_vec_list)}
            vec_scores = [
                _cosine_similarity(
                    q_map, {str(i): v for i, v in enumerate(self.embed_fn(ch.text))}
                )
                for ch in candidates
            ]
        else:
            idf_map = {
                tok: math.log((n_docs + 1.0) / (df_val + 1.0)) + 1.0
                for tok, df_val in df.items()
            }
            q_tf = Counter(query_tokens)
            q_tfidf = {
                tok: (cnt / len(query_tokens)) * idf_map.get(tok, 1.0)
                for tok, cnt in q_tf.items()
            }
            vec_scores = []
            for dt in doc_tokens:
                if not dt:
                    vec_scores.append(0.0)
                    continue
                d_tf = Counter(dt)
                d_tfidf = {
                    tok: (cnt / len(dt)) * idf_map.get(tok, 1.0)
                    for tok, cnt in d_tf.items()
                }
                vec_scores.append(_cosine_similarity(q_tfidf, d_tfidf))

        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        max_vec = max(vec_scores) if vec_scores else 0.0

        hits: List[VocSearchHit] = []
        for ch, b_raw, v_raw in zip(candidates, bm25_scores, vec_scores, strict=True):
            b_norm = (b_raw / max_bm25) if max_bm25 > 0 else 0.0
            v_norm = (v_raw / max_vec) if max_vec > 0 else 0.0
            hybrid = round(0.5 * b_norm + 0.5 * v_norm, 4)
            if hybrid > 0.0:
                hits.append(
                    VocSearchHit(
                        chunk=ch,
                        bm25_score=round(b_norm, 4),
                        vector_score=round(v_norm, 4),
                        hybrid_score=hybrid,
                    )
                )

        hits.sort(key=lambda h: (h.hybrid_score, h.bm25_score, h.vector_score), reverse=True)
        return hits[:top_k]

    def compute_denominator_stats(
        self,
        *,
        scenario_terms: Sequence[str],
        phenomenon_terms: Sequence[str],
        sku_names: Optional[Iterable[str]] = None,
        platforms: Optional[Iterable[str]] = None,
        published_after: Optional[str] = None,
        published_before: Optional[str] = None,
        allowed_sensitivities: Optional[Iterable[str]] = None,
        platform_label: str = "ecommerce",
        window_label: str = "首月样本窗",
        dedup_rule: str = "sku_name + author_id(optional) + normalized_text",
    ) -> VocDenominatorStats:
        """Compute explicit deduplicated valid sample denominator and matched hit count."""
        raw_total, deduped = self._filter_chunks(
            sku_names=sku_names,
            platforms=platforms,
            published_after=published_after,
            published_before=published_before,
            allowed_sensitivities=allowed_sensitivities,
            deduplicate=True,
        )
        scen_lower = [k.lower() for k in scenario_terms if k]
        phen_lower = [k.lower() for k in phenomenon_terms if k]

        matched_ev_ids: List[str] = []
        matched_count = 0
        for ch in deduped:
            low = ch.text.lower()
            if any(k in low for k in scen_lower) and any(k in low for k in phen_lower):
                matched_count += 1
                if ch.evidence_id not in matched_ev_ids:
                    matched_ev_ids.append(ch.evidence_id)

        return VocDenominatorStats(
            raw_total=raw_total,
            deduped_valid_total=len(deduped),
            dedup_rule=dedup_rule,
            matched_count=matched_count,
            platform=platform_label,
            window=window_label,
            matched_evidence_ids=matched_ev_ids,
        )

    def search_counterexamples(
        self,
        *,
        scenario_terms: Sequence[str],
        positive_terms: Sequence[str] = _POSITIVE_HINTS,
        sku_names: Optional[Iterable[str]] = None,
        allowed_sensitivities: Optional[Iterable[str]] = None,
        top_k: int = 3,
    ) -> List[VocSearchHit]:
        """Retrieve positive/normal counterexamples in the same scenario to prevent cherry-picking."""
        query = " ".join([*scenario_terms, *positive_terms])
        raw_hits = self.search(
            query,
            top_k=max(top_k * 2, 6),
            sku_names=sku_names,
            allowed_sensitivities=allowed_sensitivities,
        )
        scen_lower = [k.lower() for k in scenario_terms if k]
        pos_lower = [k.lower() for k in positive_terms if k]

        filtered: List[VocSearchHit] = []
        for hit in raw_hits:
            low = hit.chunk.text.lower()
            if any(k in low for k in scen_lower) and any(k in low for k in pos_lower):
                filtered.append(hit)
            if len(filtered) >= top_k:
                break
        return filtered
