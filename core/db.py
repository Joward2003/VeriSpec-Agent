"""Per-run SQLite persistence and evidence_registry.json exporter."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.env import EnvironmentBackend
from core.schemas import (
    ActionRecommendation,
    AuditableClaim,
    CalculationWorksheet,
    EvidenceRecord,
)


class RunDatabase:
    """Isolated SQLite store scoped to a single EnvironmentBackend run workspace."""

    def __init__(self, env: EnvironmentBackend) -> None:
        self.env = env
        self.db_path: Path = env.resolve_path("db/specaudit.db")
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS evidence_records (
                    evidence_id TEXT PRIMARY KEY,
                    sku_name TEXT NOT NULL,
                    sensitivity TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sku_specs (
                    sku_name TEXT NOT NULL,
                    field_name TEXT NOT NULL,
                    field_value_json TEXT NOT NULL,
                    unit TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    comparable_conditions_json TEXT NOT NULL,
                    PRIMARY KEY (sku_name, field_name)
                );
                CREATE TABLE IF NOT EXISTS calculation_worksheets (
                    worksheet_id TEXT PRIMARY KEY,
                    metric_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS claims (
                    claim_id TEXT PRIMARY KEY,
                    claim_version INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recommendations (
                    rec_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS node_executions (
                    node_name TEXT NOT NULL,
                    plan_version INTEGER NOT NULL,
                    result_json TEXT NOT NULL,
                    PRIMARY KEY (node_name, plan_version)
                );
                """
            )

    def save_evidence(self, record: EvidenceRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evidence_records
                (evidence_id, sku_name, sensitivity, sha256, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    record.evidence_id,
                    record.sku_name,
                    record.sensitivity,
                    record.sha256,
                    record.model_dump_json(),
                ),
            )

    def get_evidence(self, evidence_id: str) -> Optional[EvidenceRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM evidence_records WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
        return EvidenceRecord.model_validate_json(row["payload_json"]) if row else None

    def list_evidence(self, exclude_internal: bool = False) -> List[EvidenceRecord]:
        query = "SELECT payload_json FROM evidence_records"
        if exclude_internal:
            query += " WHERE sensitivity IN ('public', 'licensed')"
        query += " ORDER BY evidence_id"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [EvidenceRecord.model_validate_json(r["payload_json"]) for r in rows]

    def export_evidence_registry(
        self, output_rel_path: str = "exports/evidence_registry.json", external_demo: bool = False
    ) -> Path:
        records = self.list_evidence(exclude_internal=external_demo)
        payload = [r.model_dump() for r in records]
        return self.env.write_text(
            output_rel_path, json.dumps(payload, ensure_ascii=False, indent=2)
        )

    def save_spec(
        self,
        sku_name: str,
        field_name: str,
        value: Any,
        unit: str,
        evidence_id: str,
        comparable_conditions: Dict[str, str],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sku_specs
                (sku_name, field_name, field_value_json, unit, evidence_id, comparable_conditions_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    sku_name,
                    field_name,
                    json.dumps(value, ensure_ascii=False),
                    unit,
                    evidence_id,
                    json.dumps(comparable_conditions, ensure_ascii=False),
                ),
            )

    def get_specs(self, sku_name: str) -> Dict[str, Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT field_name, field_value_json, unit, evidence_id, comparable_conditions_json "
                "FROM sku_specs WHERE sku_name = ?",
                (sku_name,),
            ).fetchall()
        return {
            r["field_name"]: {
                "value": json.loads(r["field_value_json"]),
                "unit": r["unit"],
                "evidence_id": r["evidence_id"],
                "comparable_conditions": json.loads(r["comparable_conditions_json"]),
            }
            for r in rows
        }

    def save_worksheet(self, worksheet: CalculationWorksheet) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO calculation_worksheets
                (worksheet_id, metric_name, payload_json)
                VALUES (?, ?, ?)
                """,
                (worksheet.worksheet_id, worksheet.metric_name, worksheet.model_dump_json()),
            )

    def get_worksheet(self, worksheet_id: str) -> Optional[CalculationWorksheet]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM calculation_worksheets WHERE worksheet_id = ?",
                (worksheet_id,),
            ).fetchone()
        return CalculationWorksheet.model_validate_json(row["payload_json"]) if row else None

    def list_worksheets(self) -> List[CalculationWorksheet]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM calculation_worksheets ORDER BY worksheet_id"
            ).fetchall()
        return [CalculationWorksheet.model_validate_json(r["payload_json"]) for r in rows]

    def save_claim(self, claim: AuditableClaim) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO claims (claim_id, claim_version, payload_json)
                VALUES (?, ?, ?)
                """,
                (claim.claim_id, claim.claim_version, claim.model_dump_json()),
            )

    def get_claim(self, claim_id: str) -> Optional[AuditableClaim]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM claims WHERE claim_id = ?", (claim_id,)
            ).fetchone()
        return AuditableClaim.model_validate_json(row["payload_json"]) if row else None

    def list_claims(self) -> List[AuditableClaim]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM claims ORDER BY claim_id"
            ).fetchall()
        return [AuditableClaim.model_validate_json(r["payload_json"]) for r in rows]

    def save_recommendation(self, rec: ActionRecommendation) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO recommendations (rec_id, payload_json)
                VALUES (?, ?)
                """,
                (rec.rec_id, rec.model_dump_json()),
            )

    def list_recommendations(self) -> List[ActionRecommendation]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM recommendations ORDER BY rec_id"
            ).fetchall()
        return [ActionRecommendation.model_validate_json(r["payload_json"]) for r in rows]

    def record_node_execution(
        self, node_name: str, plan_version: int, result: Dict[str, Any]
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO node_executions (node_name, plan_version, result_json)
                VALUES (?, ?, ?)
                """,
                (node_name, plan_version, json.dumps(result, ensure_ascii=False)),
            )

    def get_node_execution(
        self, node_name: str, plan_version: int
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM node_executions WHERE node_name = ? AND plan_version = ?",
                (node_name, plan_version),
            ).fetchone()
        return json.loads(row["result_json"]) if row else None
