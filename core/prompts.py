"""SWE-agent style YAML prompt template loader and safe {{var}} renderer."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")
DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parent.parent / "configs" / "prompts.yaml"


def render_template(template: str, variables: Dict[str, Any]) -> str:
    """Safely render ``{{var}}`` placeholders without interpreting JSON ``{}`` braces.

    Any variable value containing ``{`` or ``}`` is inserted verbatim, avoiding
    ``str.format()`` injection or KeyError crashes on JSON examples.
    """

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in variables:
            return match.group(0)
        val = variables[key]
        if isinstance(val, (dict, list)):
            return json.dumps(val, ensure_ascii=False, indent=2)
        return "" if val is None else str(val)

    return _PLACEHOLDER_RE.sub(_replace, template)


@dataclass(frozen=True)
class PromptTemplate:
    """Pair of system and instance prompt templates loaded from YAML."""

    name: str
    description: str
    system_template: str
    instance_template: str

    def render(self, variables: Dict[str, Any]) -> Tuple[str, str]:
        """Render both system and instance templates with ``variables``."""
        return (
            render_template(self.system_template, variables),
            render_template(self.instance_template, variables),
        )


class PromptRegistry:
    """Loads named prompt templates from ``configs/prompts.yaml``."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else DEFAULT_PROMPTS_PATH
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        self.version = str(raw.get("version", "1.0"))
        self._templates: Dict[str, PromptTemplate] = {}
        prompts_map = raw.get("prompts") or {}
        for name, item in prompts_map.items():
            if not isinstance(item, dict):
                continue
            self._templates[str(name)] = PromptTemplate(
                name=str(name),
                description=str(item.get("description", "")),
                system_template=str(item.get("system_template", "")),
                instance_template=str(item.get("instance_template", "")),
            )

    def get(self, name: str) -> PromptTemplate:
        """Return the named PromptTemplate or raise KeyError."""
        if name not in self._templates:
            raise KeyError(f"Unknown prompt template '{name}' in {self.path}")
        return self._templates[name]

    def list_names(self) -> list[str]:
        """Return available template names."""
        return sorted(self._templates.keys())
