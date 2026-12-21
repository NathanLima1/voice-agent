"""
Ações tipadas (open_app, media_control, open_url)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
class AgentSettings(StrictModel):
    name: str = "weaver"
    language: str = "pt"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    
class AudioSettings(StrictModel):
    sample_rate: int = Field(default=16000, gt=0)
    channels: int = Field(default=1, ge=1, le=2)
    frame_samples: int = Field(default=1280, gt=0)
    listen_seconds: float = Field(default=5.0, gt=0)
    cooldown_seconds: float = Field(default=1.0, ge=0)
    input_device: int | str | None = None
    
class WakeWordSettings(StrictModel):
    model_path: Path = Path("models/weaver.onnx")
    threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    fallback_to_builtin: bool = True
    
    
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentSettings(StrictModel):
    name: str = "weaver"
    language: str = "pt"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class AudioSettings(StrictModel):
    sample_rate: int = Field(default=16000, gt=0)
    channels: int = Field(default=1, ge=1, le=2)
    frame_samples: int = Field(default=1280, gt=0)
    listen_seconds: float = Field(default=5.0, gt=0)
    cooldown_seconds: float = Field(default=1.0, ge=0)
    input_device: int | str | None = None


class WakeWordSettings(StrictModel):
    model_path: Path = Path("models/weaver.onnx")
    threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    fallback_to_builtin: bool = True
    
class SttSettings(StrictModel):
    engine: Literal["faster-whisper"] = "faster-whisper"
    model_size: str = "small"
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    compute_type: str = "int8"


class BrowserSettings(StrictModel):
    command: str = "brave-browser"
    new_window: bool = True
    allowed_domains: list[str] = Field(default_factory=lambda: ["youtube.com", "www.youtube.com"])

    @field_validator("allowed_domains")
    @classmethod
    def normalize_domains(cls, domains: list[str]) -> list[str]:
        cleaned = [d.strip().lower() for d in domains if d.strip()]
        if not cleaned:
            raise ValueError("allowed_domains não pode ficar vazio")
        return cleaned


class ActionsSettings(StrictModel):
    allowed_apps: dict[str, str] = Field(default_factory=dict)
    media_player_prefer: str = "brave"


class LlmFallbackSettings(StrictModel):
    enabled: bool = False
    provider: Literal["ollama"] = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b"
    timeout_seconds: float = Field(default=8.0, gt=0)


class Settings(StrictModel):
    agent: AgentSettings = Field(default_factory=AgentSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    wakeword: WakeWordSettings = Field(default_factory=WakeWordSettings)
    stt: SttSettings = Field(default_factory=SttSettings)
    browser: BrowserSettings = Field(default_factory=BrowserSettings)
    actions: ActionsSettings = Field(default_factory=ActionsSettings)
    llm_fallback: LlmFallbackSettings = Field(default_factory=LlmFallbackSettings)


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_settings(
    path: Path = Path("config/settings.yaml"),
    override_path: Path | None = Path("config/settings.local.yaml"),
) -> Settings:
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de configuração não encontrado: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Raiz de settings.yaml deve ser um mapeamento")

    if override_path and override_path.exists():
        local_raw = yaml.safe_load(override_path.read_text(encoding="utf-8")) or {}
        if not isinstance(local_raw, dict):
            raise ValueError("Raiz de settings.local.yaml deve ser um mapeamento")
        raw = _deep_merge(raw, local_raw)

    return Settings.model_validate(raw)