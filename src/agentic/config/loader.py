"""Load and validate an agent.yaml into a typed AgentConfig.

Supports ${ENV_VAR} and ${ENV_VAR:default} interpolation so YAML files can be
committed while secrets and per-environment values stay in the environment.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

from agentic.config.schema import AgentConfig

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def _interpolate(value):
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            return os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else "")
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


def load_agent_config(path: str | Path) -> AgentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return AgentConfig.model_validate(_interpolate(raw))
