"""Zero-tool structured LLM client supporting OpenAI-compatible and Gemini APIs."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_STREAM_HANDLER: ContextVar[Optional[Callable[[Dict[str, Any]], None]]] = ContextVar(
    "_STREAM_HANDLER", default=None
)

CHINESE_COT_INSTRUCTION = (
    "【思维链语言规范】若模型开启内部思考推演（reasoning_content / thinking），"
    "必须全程使用自然流畅的简体中文进行思考分析，严禁使用英文输出思考过程。"
)


def _with_chinese_cot_rule(system_prompt: str) -> str:
    base = str(system_prompt or "")
    if "思维链语言规范" in base:
        return base
    if not base.strip():
        return CHINESE_COT_INSTRUCTION
    return f"{base.rstrip()}\n\n{CHINESE_COT_INSTRUCTION}"


@contextmanager
def llm_stream_context(handler: Optional[Callable[[Dict[str, Any]], None]]) -> Iterator[None]:
    """Attach a per-context callback to receive live OpenAI SSE deltas during execution."""
    token = _STREAM_HANDLER.set(handler)
    try:
        yield
    finally:
        _STREAM_HANDLER.reset(token)


class LLMUnavailableError(RuntimeError):
    """Raised when no LLM provider/key is configured or the remote API call fails."""


def load_dotenv_file(dotenv_path: Optional[Path] = None, *, override: bool = False) -> None:
    """Load simple KEY=VALUE lines from ``.env`` into ``os.environ``."""
    path = Path(dotenv_path) if dotenv_path else (Path(__file__).resolve().parent.parent / ".env")
    if not path.exists() or not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val != "" and (override or key not in os.environ):
            os.environ[key] = val


def extract_json_object(text: str | None) -> Dict[str, Any]:
    """Extract a JSON dictionary from raw or markdown-fenced LLM output."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Empty LLM response")
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        cleaned = match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start or cleaned.startswith("["):
            raise ValueError("Could not extract JSON object from LLM output") from None
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            raise ValueError("Could not extract JSON object from LLM output") from None
    if isinstance(parsed, dict):
        return parsed
    raise ValueError("LLM output must be a JSON object")


def _parse_timeout_seconds(raw: Optional[str], default: float = 30.0) -> float:
    """Parse an env timeout string into a positive finite float, falling back on invalid inputs."""
    text = (raw or "").strip()
    if not text:
        return default
    try:
        val = float(text)
    except ValueError:
        return default
    if not math.isfinite(val) or val <= 0.0:
        return default
    return val


@dataclass(frozen=True)
class LLMConfig:
    """Runtime configuration resolved from environment variables."""

    provider: str = "auto"  # auto | openai | gemini
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    timeout_seconds: float = 30.0

    @classmethod
    def from_env(
        cls,
        dotenv_path: Optional[Path] = None,
        *,
        override_dotenv: bool = False,
    ) -> "LLMConfig":
        """Resolve LLM configuration from ``os.environ`` and optional ``.env`` file."""
        load_dotenv_file(dotenv_path, override=override_dotenv)
        return cls(
            provider=(os.getenv("SPECAUDIT_LLM_PROVIDER", "auto") or "auto").strip().lower(),
            openai_api_key=(os.getenv("OPENAI_API_KEY", "") or "").strip(),
            openai_base_url=(os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1") or "https://api.openai.com/v1").rstrip("/"),
            openai_model=(os.getenv("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini").strip(),
            gemini_api_key=(os.getenv("GEMINI_API_KEY", "") or "").strip(),
            gemini_model=(os.getenv("GEMINI_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash").strip(),
            timeout_seconds=_parse_timeout_seconds(os.getenv("SPECAUDIT_LLM_TIMEOUT")),
        )

    def resolve_provider(self) -> Optional[str]:
        """Return concrete provider ('openai' | 'gemini') or None if unconfigured."""
        if self.provider == "openai":
            return "openai" if self.openai_api_key else None
        if self.provider == "gemini":
            return "gemini" if self.gemini_api_key else None
        if self.openai_api_key:
            return "openai"
        if self.gemini_api_key:
            return "gemini"
        return None


class StructuredLLMClient:
    """Zero-tool structured JSON client with injectable ``httpx`` transport."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        *,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        self.transport = transport

    @property
    def active_provider(self) -> Optional[str]:
        """Concrete configured provider name, or None when running offline."""
        return self.config.resolve_provider()

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: Optional[list[Any]] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Execute a Zero-Tool JSON completion via OpenAI-compatible or Gemini REST API.

        Enforces Defense 3 (Zero-Tool): ``tools`` MUST be ``None`` (or empty).
        """
        if tools:
            raise ValueError("Zero-Tool violation: StructuredLLMClient refuses non-empty tools.")
        provider = self.active_provider
        if not provider:
            raise LLMUnavailableError("No LLM API key configured (OPENAI_API_KEY / GEMINI_API_KEY).")
        if provider == "openai":
            return self._call_openai(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature)
        if provider == "gemini":
            return self._call_gemini(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature)
        raise LLMUnavailableError(f"Unsupported LLM provider: {provider}")

    def _build_http_client(self) -> httpx.Client:
        timeout: Any = (
            httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=15.0)
            if self.config.timeout_seconds > 120.0
            else self.config.timeout_seconds
        )
        kwargs: Dict[str, Any] = {"timeout": timeout}
        if self.transport is not None:
            kwargs["transport"] = self.transport
        return httpx.Client(**kwargs)

    def _stream_openai_chat(
        self,
        *,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        on_delta: Callable[[Dict[str, Any]], None],
    ) -> Dict[str, Any]:
        """Execute an OpenAI-compatible chat request with SSE streaming and live delta callbacks."""
        stream_payload = {**payload, "stream": True}
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls_map: Dict[int, Dict[str, Any]] = {}
        last_emit = 0.0

        def _safe_emit(force: bool = False) -> None:
            nonlocal last_emit
            now = time.monotonic()
            if not force and (now - last_emit) < 0.1:
                return
            last_emit = now
            t_names = [
                str((tc.get("function") or {}).get("name") or "")
                for _, tc in sorted(tool_calls_map.items())
                if str((tc.get("function") or {}).get("name") or "")
            ]
            try:
                on_delta(
                    {
                        "reasoning_content": "".join(reasoning_parts),
                        "content": "".join(content_parts),
                        "tool_names": t_names,
                    }
                )
            except Exception:
                pass

        with self._build_http_client() as client:
            with client.stream("POST", url, headers=headers, json=stream_payload) as resp:
                resp.raise_for_status()
                ctype = (resp.headers.get("content-type") or "").lower()
                if "text/event-stream" not in ctype:
                    raw_bytes = resp.read()
                    body = json.loads(raw_bytes.decode("utf-8"))
                    message = body["choices"][0]["message"]
                    msg_content = str(message.get("content") or "")
                    msg_reason = str(message.get("reasoning_content") or message.get("reasoning") or "")
                    msg_tcs = list(message.get("tool_calls") or [])
                    if msg_reason:
                        reasoning_parts.append(msg_reason)
                    if msg_content:
                        content_parts.append(msg_content)
                    for idx, tc in enumerate(msg_tcs):
                        if isinstance(tc, dict):
                            tool_calls_map[idx] = tc
                    _safe_emit(force=True)
                    return {
                        "content": msg_content,
                        "reasoning_content": msg_reason,
                        "tool_calls": msg_tcs,
                        "function_call": message.get("function_call"),
                    }

                for line in resp.iter_lines():
                    if not line:
                        continue
                    stripped = line.strip()
                    if not stripped.startswith("data:"):
                        continue
                    data_str = stripped[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0] or {}).get("delta") or {}
                    r_tok = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(r_tok, str) and r_tok:
                        reasoning_parts.append(r_tok)
                    c_tok = delta.get("content")
                    if isinstance(c_tok, str) and c_tok:
                        content_parts.append(c_tok)
                    for tc_delta in (delta.get("tool_calls") or []):
                        if not isinstance(tc_delta, dict):
                            continue
                        idx = int(tc_delta.get("index", 0))
                        entry = tool_calls_map.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc_delta.get("id"):
                            entry["id"] = str(tc_delta["id"])
                        if tc_delta.get("type"):
                            entry["type"] = str(tc_delta["type"])
                        fn_d = tc_delta.get("function") or {}
                        if isinstance(fn_d, dict):
                            if fn_d.get("name"):
                                entry["function"]["name"] += str(fn_d["name"])
                            if fn_d.get("arguments"):
                                entry["function"]["arguments"] += str(fn_d["arguments"])
                    _safe_emit(force=False)

        _safe_emit(force=True)
        ordered_tcs = [tc for _, tc in sorted(tool_calls_map.items())]
        return {
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "tool_calls": ordered_tcs,
            "function_call": None,
        }

    def _call_openai(self, *, system_prompt: str, user_prompt: str, temperature: float) -> Dict[str, Any]:
        url = f"{self.config.openai_base_url}/chat/completions"
        payload = {
            "model": self.config.openai_model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _with_chinese_cot_rule(system_prompt)},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "Content-Type": "application/json",
        }
        stream_handler = _STREAM_HANDLER.get()
        try:
            if stream_handler is not None:
                message = self._stream_openai_chat(
                    url=url,
                    headers=headers,
                    payload=payload,
                    on_delta=stream_handler,
                )
            else:
                with self._build_http_client() as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    body = resp.json()
                message = body["choices"][0]["message"]
            if message.get("tool_calls") or message.get("function_call"):
                raise LLMUnavailableError("Zero-Tool violation: model requested a tool.")
            parsed = extract_json_object(str(message.get("content") or ""))
            parsed.setdefault("_provider", f"openai:{self.config.openai_model}")
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                parsed.setdefault("_reasoning_content", reasoning.strip())
            return parsed
        except LLMUnavailableError:
            raise
        except Exception as exc:
            raise LLMUnavailableError(f"OpenAI completion failed ({type(exc).__name__})") from exc

    def complete_with_tools(
        self,
        *,
        messages: list[Dict[str, Any]],
        tools: list[Dict[str, Any]],
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Execute a tool-enabled OpenAI-compatible chat completion for autonomous sandbox agents."""
        provider = self.active_provider
        if not provider:
            raise LLMUnavailableError("未配置可用大模型 API Key（OPENAI_API_KEY / GEMINI_API_KEY）。")
        if provider != "openai":
            raise LLMUnavailableError(f"当前自主工具调用模式需要 OpenAI 兼容接口（当前为 {provider}）。")

        patched_messages: List[Dict[str, Any]] = []
        injected_sys = False
        for msg in messages:
            if not injected_sys and isinstance(msg, dict) and msg.get("role") == "system":
                patched_messages.append(
                    {**msg, "content": _with_chinese_cot_rule(str(msg.get("content") or ""))}
                )
                injected_sys = True
            else:
                patched_messages.append(msg)
        if not injected_sys:
            patched_messages.insert(0, {"role": "system", "content": CHINESE_COT_INSTRUCTION})

        url = f"{self.config.openai_base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.config.openai_model,
            "temperature": temperature,
            "messages": patched_messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "Content-Type": "application/json",
        }
        stream_handler = _STREAM_HANDLER.get()
        try:
            if stream_handler is not None:
                message = self._stream_openai_chat(
                    url=url,
                    headers=headers,
                    payload=payload,
                    on_delta=stream_handler,
                )
            else:
                with self._build_http_client() as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    body = resp.json()
                message = body["choices"][0]["message"]
            return {
                "content": str(message.get("content") or ""),
                "reasoning_content": str(message.get("reasoning_content") or ""),
                "tool_calls": list(message.get("tool_calls") or []),
                "provider": f"openai:{self.config.openai_model}",
            }
        except LLMUnavailableError:
            raise
        except Exception as exc:
            raise LLMUnavailableError(f"Tool-enabled LLM call failed: {exc}") from exc

    def _call_gemini(self, *, system_prompt: str, user_prompt: str, temperature: float) -> Dict[str, Any]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.gemini_model}:generateContent"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        try:
            with self._build_http_client() as client:
                resp = client.post(
                    url,
                    params={"key": self.config.gemini_api_key},
                    headers={"Content-Type": "application/json"},
                    json=payload,
                )
                resp.raise_for_status()
                body = resp.json()
            candidates = body.get("candidates") or []
            parts = (candidates[0].get("content") or {}).get("parts") or []
            if any("functionCall" in part for part in parts):
                raise LLMUnavailableError("Zero-Tool violation: model requested a tool.")
            text = "".join(str(p.get("text", "")) for p in parts)
            parsed = extract_json_object(text)
            parsed.setdefault("_provider", f"gemini:{self.config.gemini_model}")
            return parsed
        except LLMUnavailableError:
            raise
        except Exception as exc:
            raise LLMUnavailableError("Gemini completion failed") from exc
