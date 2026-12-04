"""Deterministic Python metric calculator with comparable-condition & multi-variable guards."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from core.schemas import CalculationWorksheet


class ComparableConditionError(ValueError):
    """Raised when attempting to compare SKUs across mismatched region/channel/price_type/date."""


def normalize_storage_gb(value: float, unit: str) -> float:
    """Convert storage capacity deterministically to GB."""
    normalized = unit.strip().upper()
    if normalized == "GB":
        return float(value)
    if normalized == "TB":
        return float(value) * 1024.0
    raise ValueError(f"Unsupported storage unit: {unit!r}")


def _assert_comparable(cond_a: Dict[str, str], cond_b: Dict[str, str]) -> None:
    required_keys = ("region", "channel", "price_type", "date")
    for key in required_keys:
        val_a = cond_a.get(key)
        val_b = cond_b.get(key)
        if not val_a or not val_b or val_a != val_b:
            raise ComparableConditionError(
                f"Comparable condition mismatch on {key!r}: {val_a!r} vs {val_b!r}"
            )


def compute_sku_price_diff(
    worksheet_id: str,
    sku_a: Dict[str, Any],
    sku_b: Dict[str, Any],
) -> CalculationWorksheet:
    """Compute price difference (sku_b - sku_a) under locked comparable conditions.

    Automatically guards against single-factor attribution when multiple specs (e.g. RAM + storage)
    change simultaneously.
    """
    _assert_comparable(sku_a["comparable_conditions"], sku_b["comparable_conditions"])
    price_a = float(sku_a["price_cny"])
    price_b = float(sku_b["price_cny"])
    diff = round(price_b - price_a, 2)
    if diff.is_integer():
        diff_out: Any = int(diff)
    else:
        diff_out = diff

    ram_changed = sku_a.get("ram_gb") != sku_b.get("ram_gb")
    storage_changed = sku_a.get("storage_gb") != sku_b.get("storage_gb")
    attribution_note: Optional[str] = None
    if ram_changed and storage_changed:
        attribution_note = (
            "多变量同时变化（RAM 与存储容量均不同），仅报告版本总价差，严禁将溢价单独归因于存储或内存。"
        )

    return CalculationWorksheet(
        worksheet_id=worksheet_id,
        metric_name="sku_price_diff_cny",
        comparable_conditions=dict(sku_a["comparable_conditions"]),
        formula=f"{sku_b['sku_name']}.price_cny - {sku_a['sku_name']}.price_cny",
        unit="CNY",
        denominator=None,
        input_records=[
            {
                "sku_name": sku_a["sku_name"],
                "field": "price_cny",
                "value": sku_a["price_cny"],
                "ram_gb": sku_a.get("ram_gb"),
                "storage_gb": sku_a.get("storage_gb"),
                "evidence_id": sku_a["evidence_id"],
            },
            {
                "sku_name": sku_b["sku_name"],
                "field": "price_cny",
                "value": sku_b["price_cny"],
                "ram_gb": sku_b.get("ram_gb"),
                "storage_gb": sku_b.get("storage_gb"),
                "evidence_id": sku_b["evidence_id"],
            },
        ],
        result=diff_out,
        attribution_note=attribution_note,
        canonical_statement=f"版本总价差为 {diff_out} 元",
    )


def compute_within_sample_support(
    worksheet_id: str,
    feature_name: str,
    sku_records: List[Dict[str, Any]],
    comparable_conditions: Dict[str, str],
) -> CalculationWorksheet:
    """Count within-sample feature support without extrapolating to market-wide penetration."""
    valid_records = [r for r in sku_records if r.get("value") is not None]
    missing_skus = [r["sku_name"] for r in sku_records if r.get("value") is None]
    supported_count = sum(1 for r in valid_records if bool(r["value"]))
    total_valid = len(valid_records)

    note = f"仅代表本次入选 {total_valid} 款有效样本内统计，不代表全行业普及率。"
    if missing_skus:
        note += f" 缺失样本({len(missing_skus)}款)已标记 N/A 并跳过: {', '.join(missing_skus)}。"

    return CalculationWorksheet(
        worksheet_id=worksheet_id,
        metric_name=f"within_sample_support_{feature_name}",
        comparable_conditions=comparable_conditions,
        formula=f"count({feature_name} == True) / count(non_null)",
        unit="count_ratio",
        denominator=total_valid,
        input_records=sku_records,
        result=f"{supported_count}/{total_valid}",
        attribution_note=note,
        canonical_statement=(
            f"本次对比的 {total_valid} 款有效样本中有 {supported_count} 款支持 {feature_name}"
        ),
    )


def compute_voc_mention_rate(
    worksheet_id: str,
    topic: str,
    matched_count: int,
    deduped_valid_total: int,
    platform: str,
    window: str,
    dedup_rule: str,
    evidence_ids: List[str],
) -> CalculationWorksheet:
    """Compute VOC mention rate requiring an explicit deduplicated denominator."""
    if deduped_valid_total <= 0:
        raise ValueError("deduped_valid_total must be > 0 to compute a VOC mention rate")
    if matched_count < 0 or matched_count > deduped_valid_total:
        raise ValueError(
            f"Invalid matched_count={matched_count} for denominator={deduped_valid_total}"
        )

    rate_pct = round((matched_count / deduped_valid_total) * 100, 2)
    return CalculationWorksheet(
        worksheet_id=worksheet_id,
        metric_name=f"voc_mention_rate_{topic}",
        comparable_conditions={
            "platform": platform,
            "window": window,
            "dedup_rule": dedup_rule,
        },
        formula=f"({matched_count} / {deduped_valid_total}) * 100",
        unit="%",
        denominator=deduped_valid_total,
        input_records=[
            {"topic": topic, "matched_count": matched_count, "evidence_ids": evidence_ids}
        ],
        result=rate_pct,
        attribution_note=f"基于 {platform} ({window}) 去重后有效样本分母 {deduped_valid_total} 条计算。",
        canonical_statement=(
            f"{topic} 提及率为 {rate_pct}%（{matched_count}/{deduped_valid_total}）"
        ),
    )


def _format_scalar(value: float) -> Any:
    rounded = round(value, 2)
    return int(rounded) if rounded.is_integer() else rounded


def compute_spec_range_summary(
    worksheet_id: str,
    field_name: str,
    unit: str,
    sku_records: List[Dict[str, Any]],
    comparable_conditions: Dict[str, str],
) -> CalculationWorksheet:
    """Compute within-sample min-to-max hardware specification span across valid SKUs."""
    valid: List[tuple[Dict[str, Any], float]] = []
    missing_skus: List[str] = []
    for rec in sku_records:
        raw_val = rec.get("value")
        if raw_val is None or isinstance(raw_val, bool):
            missing_skus.append(str(rec.get("sku_name", "")))
            continue
        if isinstance(raw_val, (int, float)):
            fval = float(raw_val)
            if math.isfinite(fval):
                valid.append((rec, fval))
            else:
                missing_skus.append(str(rec.get("sku_name", "")))
        else:
            missing_skus.append(str(rec.get("sku_name", "")))

    if len(valid) < 2:
        raise ValueError(
            f"Need at least 2 valid numeric records for {field_name}, got {len(valid)}"
        )

    min_rec, min_val = min(valid, key=lambda item: item[1])
    max_rec, max_val = max(valid, key=lambda item: item[1])
    span_out = _format_scalar(max_val - min_val)
    min_out = _format_scalar(min_val)
    max_out = _format_scalar(max_val)

    input_records: List[Dict[str, Any]] = [
        {
            "sku_name": str(rec["sku_name"]),
            "field": field_name,
            "value": _format_scalar(val),
            "evidence_id": rec["evidence_id"],
        }
        for rec, val in valid
    ]
    note = (
        f"仅统计本次入选 {len(valid)} 款有效样本内的 {field_name} 配置梯度"
        f"（最小：{min_rec['sku_name']}={min_out}{unit}；最大：{max_rec['sku_name']}={max_out}{unit}），不反推 BOM 成本。"
    )
    if missing_skus:
        note += f" 缺失样本({len(missing_skus)}款)已标记 N/A: {', '.join(missing_skus)}。"

    return CalculationWorksheet(
        worksheet_id=worksheet_id,
        metric_name=f"spec_range_{field_name}",
        comparable_conditions=dict(comparable_conditions),
        formula=f"max({field_name}) - min({field_name})",
        unit=unit,
        denominator=len(valid),
        input_records=input_records,
        result=span_out,
        attribution_note=note,
        canonical_statement=(
            f"样本内 {field_name} 跨度为 {span_out} {unit}（{min_out} {unit} 至 {max_out} {unit}）"
        ),
    )
