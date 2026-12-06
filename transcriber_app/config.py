from __future__ import annotations

import os
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INSTALL_ROOT = Path(os.environ.get("TRANSCRIBER_INSTALL_ROOT", PROJECT_ROOT)).resolve()
APP_DATA_DIR = Path(
    os.environ.get(
        "TRANSCRIBER_DATA_DIR",
        Path(os.environ.get("LOCALAPPDATA", PROJECT_ROOT)) / "LocalAITranscriber",
    )
)
LEGACY_MODELS_DIR = INSTALL_ROOT / "models"
MODELS_DIR = APP_DATA_DIR / "models"
DEFAULT_MODEL_ID = "Systran/faster-whisper-large-v3"
DEFAULT_MODEL_REVISION = "edaa852ec7e145841d8ffdb056a99866b5f0a478"
_legacy_model_dir = LEGACY_MODELS_DIR / "faster-whisper-large-v3"
_versioned_model_dir = MODELS_DIR / f"faster-whisper-large-v3-{DEFAULT_MODEL_REVISION[:12]}"


def _legacy_model_matches_revision(model_dir: Path, revision: str) -> bool:
    manifest = model_dir / "model_manifest.json"
    try:
        value = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(value, dict) and value.get("revision") == revision:
            return True
    except (OSError, UnicodeError, json.JSONDecodeError):
        pass
    metadata = model_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        return metadata.read_text(encoding="utf-8").splitlines()[0].strip() == revision
    except (OSError, UnicodeError, IndexError):
        return False


if "TRANSCRIBER_MODEL_DIR" in os.environ:
    DEFAULT_MODEL_DIR = Path(os.environ["TRANSCRIBER_MODEL_DIR"])
elif _legacy_model_matches_revision(_legacy_model_dir, DEFAULT_MODEL_REVISION):
    DEFAULT_MODEL_DIR = _legacy_model_dir
else:
    DEFAULT_MODEL_DIR = _versioned_model_dir

SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".wmv",
    ".flv",
}

SUPPORTED_AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
    ".wma",
}

SUPPORTED_MEDIA_EXTENSIONS = SUPPORTED_VIDEO_EXTENSIONS | SUPPORTED_AUDIO_EXTENSIONS

DEFAULT_CHUNK_SECONDS = 30 * 60
MIN_CHUNK_SECONDS = 1
MAX_CHUNK_SECONDS = 6 * 60 * 60

LANGUAGE_CHOICES: Mapping[str, str | None] = MappingProxyType({
    "Automatisch erkennen": None,
    "Deutsch": "de",
    "Englisch": "en",
    "Franzoesisch": "fr",
    "Spanisch": "es",
    "Italienisch": "it",
    "Niederlaendisch": "nl",
    "Polnisch": "pl",
    "Portugiesisch": "pt",
    "Tuerkisch": "tr",
})

LANGUAGE_LABELS: Mapping[str, str] = MappingProxyType(
    {"auto": "Automatisch erkennen"}
    | {code: label for label, code in LANGUAGE_CHOICES.items() if code is not None}
)


@dataclass(frozen=True)
class QualityProfile:
    """Stable ASR profile independent from its translated UI label."""

    profile_id: str
    label: str
    description: str
    beam_size: int
    best_of: int
    temperature: float | tuple[float, ...]
    condition_on_previous_text: bool
    vad_filter: bool

    def as_transcribe_kwargs(self) -> dict[str, object]:
        temperature: float | list[float]
        if isinstance(self.temperature, tuple):
            temperature = list(self.temperature)
        else:
            temperature = self.temperature
        return {
            "beam_size": self.beam_size,
            "best_of": self.best_of,
            "temperature": temperature,
            "condition_on_previous_text": self.condition_on_previous_text,
            "vad_filter": self.vad_filter,
        }


DEFAULT_QUALITY_PROFILE_ID = "best_quality"

QUALITY_PROFILE_DEFINITIONS: Mapping[str, QualityProfile] = MappingProxyType(
    {
        "best_quality": QualityProfile(
            profile_id="best_quality",
            label="Beste Qualitaet",
            description="Whisper large-v3, groessere Suche, langsamer.",
            beam_size=5,
            best_of=5,
            temperature=(0.0, 0.2, 0.4),
            condition_on_previous_text=True,
            vad_filter=True,
        ),
        "fast": QualityProfile(
            profile_id="fast",
            label="Schneller Modus",
            description="Gleiches lokales Modell, kleinere Suche, schneller.",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=True,
        ),
    }
)

QUALITY_PROFILE_LABELS: Mapping[str, str] = MappingProxyType(
    {profile_id: profile.label for profile_id, profile in QUALITY_PROFILE_DEFINITIONS.items()}
)

_QUALITY_PROFILE_ALIASES: Mapping[str, str] = MappingProxyType(
    {profile.label: profile_id for profile_id, profile in QUALITY_PROFILE_DEFINITIONS.items()}
)


def resolve_quality_profile_id(value: str) -> str:
    """Resolve stable IDs and legacy translated labels to a stable profile ID."""

    if value in QUALITY_PROFILE_DEFINITIONS:
        return value
    return _QUALITY_PROFILE_ALIASES.get(value, value)


def get_quality_profile(value: str) -> QualityProfile | None:
    return QUALITY_PROFILE_DEFINITIONS.get(resolve_quality_profile_id(value))


# Compatibility view for callers that still use translated labels. New code should
# use QUALITY_PROFILE_DEFINITIONS and stable IDs.
QUALITY_PROFILES: Mapping[str, Mapping[str, object]] = MappingProxyType(
    {
        profile.label: MappingProxyType(
            {"description": profile.description} | profile.as_transcribe_kwargs()
        )
        for profile in QUALITY_PROFILE_DEFINITIONS.values()
    }
)
