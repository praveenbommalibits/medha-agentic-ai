"""Process-level settings (12-factor). Deployment concerns live here (env vars);
agent behaviour lives in agent.yaml. This split is what makes the template
cloud-agnostic: the same image runs anywhere by changing environment only.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AGENTIC_", extra="ignore")

    env: str = "dev"
    config: str = "configs/agent.example.yaml"
    host: str = "0.0.0.0"
    port: int = 8000
    api_keys: str = ""  # comma-separated; empty disables HTTP auth (dev only)
    data_dir: Path = Path(".agentic")
    trace_exporter: str = "jsonl"  # console | jsonl | otlp | none

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


settings = Settings()
