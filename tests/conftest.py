"""Fail-closed network and SQLite doubles for every pytest scenario."""

from __future__ import annotations

import os
import re
import socket
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest


def _blocked(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("Real I/O is disabled in pytest. Inject a mock at the boundary.")


@contextmanager
def _offline_configuration() -> Iterator[None]:
    values = {
        "OPENAI_API_KEY": "",
        "GEMINI_API_KEY": "",
        "TAVILY_API_KEY": "",
        "SERPER_API_KEY": "",
        "SPECAUDIT_LLM_TIMEOUT": "30",
        "SPECAUDIT_SEARCH_PROVIDER": "offline",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGSMITH_TRACING": "false",
    }
    with patch.dict(os.environ, values):
        yield


@pytest.hookimpl(wrapper=True)
def pytest_collection() -> Iterator[object]:
    # The LangGraph Studio graph is constructed while importing test modules.
    with (
        _offline_configuration(),
        patch("core.search.load_dotenv_file", autospec=True),
        patch("core.llm.load_dotenv_file", autospec=True),
    ):
        return (yield)


# The fake implements only the SQL shapes issued by RunDatabase. Unknown statements fail.
_INSERT = re.compile(r"INSERT(?: OR REPLACE)? INTO (\w+) \((.+)\) VALUES \((.+)\)")
_SELECT = re.compile(r"SELECT (.+?) FROM (\w+)(?: WHERE (.+?))?(?: ORDER BY (\w+))?")
_PRIMARY_KEYS = {
    "evidence_records": ("evidence_id",),
    "sku_specs": ("sku_name", "field_name"),
    "calculation_worksheets": ("worksheet_id",),
    "claims": ("claim_id",),
    "recommendations": ("rec_id",),
    "node_executions": ("node_name", "plan_version"),
}


class SqlStore:
    def __init__(self) -> None:
        self.tables = {table: {} for table in _PRIMARY_KEYS}

    def execute(self, sql: str, params: tuple = ()) -> MagicMock:
        sql = " ".join(sql.split())
        cursor = MagicMock(spec=sqlite3.Cursor)
        if insert := _INSERT.fullmatch(sql):
            table, columns, placeholders = insert.groups()
            assert placeholders == ", ".join("?" for _ in params)
            row = dict(zip(columns.split(", "), params, strict=True))
            key = tuple(row[col] for col in _PRIMARY_KEYS[table])
            if sql.startswith("INSERT INTO"):
                assert key not in self.tables[table]
            self.tables[table][key] = row
            return cursor

        select = _SELECT.fullmatch(sql)
        assert select is not None, f"Unexpected SQL: {sql}"
        columns, table, where, order = select.groups()
        rows = list(self.tables[table].values())
        if where == "sensitivity IN ('public', 'licensed')":
            rows = [row for row in rows if row["sensitivity"] in {"public", "licensed"}]
        elif where:
            filters = dict(zip(where.replace(" = ?", "").split(" AND "), params, strict=True))
            rows = [row for row in rows if all(row[col] == value for col, value in filters.items())]
        if order:
            rows.sort(key=lambda row: row[order])
        projected = [{col: row[col] for col in columns.split(", ")} for row in rows]
        cursor.fetchall.return_value = projected
        cursor.fetchone.return_value = projected[0] if projected else None
        return cursor


@pytest.fixture(autouse=True)
def isolated_boundaries() -> Iterator[None]:
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.store.memory import InMemoryStore

    stores: dict[Path, SqlStore] = {}
    savers: dict[Path, MemorySaver] = {}
    mem_stores: dict[Path, InMemoryStore] = {}

    def connect(path: str | Path, **_kwargs: object) -> MagicMock:
        key = Path(path)
        assert key.name in {
            "specaudit.db",
            "checkpoints.sqlite",
            "long_term_memory.sqlite",
        }, f"Unexpected SQLite path: {key}"
        connection = MagicMock(spec=sqlite3.Connection)
        connection.__enter__.return_value = connection
        connection.db_path = key
        if key.name == "specaudit.db":
            if key not in stores:
                stores[key] = SqlStore()
            connection.execute.side_effect = stores[key].execute
        return connection

    def make_saver(connection: MagicMock) -> MemorySaver:
        key = connection.db_path
        if key not in savers:
            saver = MemorySaver()
            saver.setup = MagicMock()
            savers[key] = saver
        return savers[key]

    def make_mem_store(connection: MagicMock) -> InMemoryStore:
        key = connection.db_path
        if key not in mem_stores:
            mem_stores[key] = InMemoryStore()
        return mem_stores[key]

    with (
        _offline_configuration(),
        patch("core.llm.load_dotenv_file", autospec=True),
        patch("core.search.load_dotenv_file", autospec=True),
        patch("sqlite3.connect", autospec=True, side_effect=connect),
        patch("core.graph.SqliteSaver", autospec=True, side_effect=make_saver),
        patch("core.memory.SqliteStore", autospec=True, side_effect=make_mem_store),
        patch.object(httpx.HTTPTransport, "handle_request", autospec=True, side_effect=_blocked) as sync_http,
        patch.object(httpx.AsyncHTTPTransport, "handle_async_request", autospec=True, side_effect=_blocked) as async_http,
        patch.object(socket.socket, "connect", side_effect=_blocked) as connect_socket,
        patch.object(socket.socket, "connect_ex", side_effect=_blocked) as connect_ex,
        patch.object(socket.socket, "bind", side_effect=_blocked) as bind_socket,
        patch.object(socket, "getaddrinfo", side_effect=_blocked) as resolve_dns,
    ):
        yield
        for boundary in (sync_http, async_http, connect_socket, connect_ex, bind_socket, resolve_dns):
            boundary.assert_not_called()


@pytest.fixture
def runner_env() -> MagicMock:
    from core.env import LocalIsolatedEnv

    env = MagicMock(spec=LocalIsolatedEnv)
    env.backend_kind = "mock"
    return env
