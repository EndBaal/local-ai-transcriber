from __future__ import annotations

import base64
import binascii
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import Mapping

from packaging.version import InvalidVersion, Version


MANIFEST_NAME = "update-manifest.json"
SIGNATURE_NAME = "update-manifest.json.sig"
MANIFEST_DOMAIN = b"LocalAITranscriber/update-manifest/v1\0"
MAX_MANIFEST_BYTES = 64 * 1024
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_KEY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_MODEL_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


class UpdateValidationError(ValueError):
    """A release failed a security or compatibility validation."""


class DuplicateJsonKeyError(UpdateValidationError):
    pass


@dataclass(frozen=True)
class Artifact:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class PythonCompatibility:
    minimum: Version
    maximum_exclusive: Version


@dataclass(frozen=True)
class ModelRelease:
    repo_id: str
    revision: str


@dataclass(frozen=True)
class UpdateManifest:
    schema_version: int
    signing_key_id: str
    release_sequence: int
    version: Version
    channel: str
    published_at: datetime
    expires_at: datetime
    min_updater_version: Version
    artifact: Artifact
    python: PythonCompatibility
    model: ModelRelease
    release_notes: str

    @property
    def tag_name(self) -> str:
        return f"v{self.version}"


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJsonKeyError(f"Doppelter JSON-Schluessel: {key}")
        result[key] = value
    return result


def _require_exact_keys(value: Mapping[str, object], expected: set[str], context: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        details = []
        if missing:
            details.append("fehlt: " + ", ".join(missing))
        if unknown:
            details.append("unbekannt: " + ", ".join(unknown))
        raise UpdateValidationError(f"Ungueltige Felder in {context} ({'; '.join(details)})")


def _require_string(value: object, name: str, *, max_length: int = 4096) -> str:
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise UpdateValidationError(f"{name} muss eine nichtleere Zeichenkette sein.")
    if any(ord(character) < 32 and character not in "\n\t" for character in value):
        raise UpdateValidationError(f"{name} enthaelt ungueltige Steuerzeichen.")
    return value


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UpdateValidationError(f"{name} muss eine positive Ganzzahl sein.")
    return value


def _parse_version(value: object, name: str) -> Version:
    raw = _require_string(value, name, max_length=64)
    try:
        parsed = Version(raw)
    except InvalidVersion as exc:
        raise UpdateValidationError(f"{name} ist ungueltig: {raw}") from exc
    if str(parsed) != raw:
        raise UpdateValidationError(f"{name} muss normalisiert angegeben werden: {parsed}")
    return parsed


def _parse_timestamp(value: object, name: str) -> datetime:
    raw = _require_string(value, name, max_length=64)
    if not raw.endswith("Z"):
        raise UpdateValidationError(f"{name} muss als UTC-Zeit mit Z angegeben werden.")
    try:
        parsed = datetime.fromisoformat(raw[:-1] + "+00:00")
    except ValueError as exc:
        raise UpdateValidationError(f"{name} ist ungueltig.") from exc
    if parsed.tzinfo is None:
        raise UpdateValidationError(f"{name} besitzt keine Zeitzone.")
    return parsed.astimezone(timezone.utc)


def _parse_artifact(value: object) -> Artifact:
    if not isinstance(value, dict):
        raise UpdateValidationError("artifact muss ein Objekt sein.")
    _require_exact_keys(value, {"name", "size", "sha256"}, "artifact")
    name = _require_string(value["name"], "artifact.name", max_length=200)
    path = PurePosixPath(name)
    if path.name != name or path.suffix.lower() != ".zip" or "\\" in name:
        raise UpdateValidationError("artifact.name muss ein einfacher ZIP-Dateiname sein.")
    size = _require_positive_int(value["size"], "artifact.size")
    if size > 2 * 1024 * 1024 * 1024:
        raise UpdateValidationError("Das Update-Artefakt ist groesser als 2 GiB.")
    digest = _require_string(value["sha256"], "artifact.sha256", max_length=64)
    if not _SHA256_RE.fullmatch(digest):
        raise UpdateValidationError("artifact.sha256 ist ungueltig.")
    return Artifact(name=name, size=size, sha256=digest)


def _parse_python(value: object) -> PythonCompatibility:
    if not isinstance(value, dict):
        raise UpdateValidationError("python muss ein Objekt sein.")
    _require_exact_keys(value, {"minimum", "maximum_exclusive"}, "python")
    minimum = _parse_version(value["minimum"], "python.minimum")
    maximum = _parse_version(value["maximum_exclusive"], "python.maximum_exclusive")
    if minimum >= maximum:
        raise UpdateValidationError("Der Python-Versionsbereich ist leer.")
    return PythonCompatibility(minimum=minimum, maximum_exclusive=maximum)


def _parse_model(value: object) -> ModelRelease:
    if not isinstance(value, dict):
        raise UpdateValidationError("model muss ein Objekt sein.")
    _require_exact_keys(value, {"repo_id", "revision"}, "model")
    repo_id = _require_string(value["repo_id"], "model.repo_id", max_length=200)
    if repo_id.count("/") != 1 or any(part in {"", ".", ".."} for part in repo_id.split("/")):
        raise UpdateValidationError("model.repo_id ist ungueltig.")
    revision = _require_string(value["revision"], "model.revision", max_length=40)
    if not _MODEL_REVISION_RE.fullmatch(revision):
        raise UpdateValidationError("model.revision muss ein vollstaendiger Commit-Hash sein.")
    return ModelRelease(repo_id=repo_id, revision=revision)


def parse_manifest(raw: bytes) -> UpdateManifest:
    if not raw or len(raw) > MAX_MANIFEST_BYTES:
        raise UpdateValidationError("Das Update-Manifest ist leer oder zu gross.")
    if raw.startswith(b"\xef\xbb\xbf"):
        raise UpdateValidationError("Das Update-Manifest darf keine UTF-8-BOM enthalten.")
    try:
        text = raw.decode("utf-8", errors="strict")
        value = json.loads(text, object_pairs_hook=_unique_object)
    except UnicodeDecodeError as exc:
        raise UpdateValidationError("Das Update-Manifest ist nicht gueltiges UTF-8.") from exc
    except json.JSONDecodeError as exc:
        raise UpdateValidationError("Das Update-Manifest ist kein gueltiges JSON.") from exc
    if not isinstance(value, dict):
        raise UpdateValidationError("Das Update-Manifest muss ein Objekt sein.")
    expected = {
        "schema_version", "signing_key_id", "release_sequence", "version", "channel",
        "published_at", "expires_at", "min_updater_version", "artifact", "python",
        "model", "release_notes",
    }
    _require_exact_keys(value, expected, "Manifest")
    schema = _require_positive_int(value["schema_version"], "schema_version")
    if schema != 1:
        raise UpdateValidationError(f"Nicht unterstuetzte Manifestversion: {schema}")
    key_id = _require_string(value["signing_key_id"], "signing_key_id", max_length=64)
    if not _KEY_ID_RE.fullmatch(key_id):
        raise UpdateValidationError("signing_key_id ist ungueltig.")
    channel = _require_string(value["channel"], "channel", max_length=16)
    if channel != "stable":
        raise UpdateValidationError("Nur stabile Releases werden akzeptiert.")
    version = _parse_version(value["version"], "version")
    if version.is_prerelease or version.is_devrelease or version.local is not None:
        raise UpdateValidationError("Vorab- und lokale Versionen sind im stabilen Kanal unzulaessig.")
    published = _parse_timestamp(value["published_at"], "published_at")
    expires = _parse_timestamp(value["expires_at"], "expires_at")
    if expires <= published:
        raise UpdateValidationError("expires_at muss nach published_at liegen.")
    notes = _require_string(value["release_notes"], "release_notes", max_length=20_000)
    return UpdateManifest(
        schema_version=schema,
        signing_key_id=key_id,
        release_sequence=_require_positive_int(value["release_sequence"], "release_sequence"),
        version=version,
        channel=channel,
        published_at=published,
        expires_at=expires,
        min_updater_version=_parse_version(value["min_updater_version"], "min_updater_version"),
        artifact=_parse_artifact(value["artifact"]),
        python=_parse_python(value["python"]),
        model=_parse_model(value["model"]),
        release_notes=notes,
    )


def verify_manifest_signature(
    raw_manifest: bytes,
    raw_signature: bytes,
    trusted_keys: Mapping[str, str],
) -> UpdateManifest:
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise UpdateValidationError(
            "Die kryptografische Updatepruefung ist nicht installiert. Bitte Setup erneut ausfuehren."
        ) from exc
    manifest = parse_manifest(raw_manifest)
    encoded_key = trusted_keys.get(manifest.signing_key_id)
    if encoded_key is None:
        raise UpdateValidationError("Das Manifest wurde mit einem unbekannten Schluessel signiert.")
    try:
        public_key_bytes = base64.b64decode(encoded_key, validate=True)
        signature = base64.b64decode(raw_signature.strip(), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise UpdateValidationError("Public Key oder Signatur ist kein gueltiges Base64.") from exc
    if len(public_key_bytes) != 32 or len(signature) != 64:
        raise UpdateValidationError("Public Key oder Signatur besitzt eine ungueltige Laenge.")
    try:
        Ed25519PublicKey.from_public_bytes(public_key_bytes).verify(
            signature, MANIFEST_DOMAIN + raw_manifest
        )
    except (InvalidSignature, ValueError) as exc:
        raise UpdateValidationError("Die Signatur des Update-Manifests ist ungueltig.") from exc
    return manifest


def validate_release_eligibility(
    manifest: UpdateManifest,
    *,
    current_version: str,
    current_sequence: int,
    release_tag: str,
    now: datetime | None = None,
) -> bool:
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if release_tag != manifest.tag_name:
        raise UpdateValidationError("Release-Tag und Manifestversion stimmen nicht ueberein.")
    installed = Version(current_version)
    # An expired manifest for the version already installed is harmless and
    # should not turn a successful manual check into an alarming error.
    if manifest.version <= installed:
        return False
    if manifest.published_at > moment + timedelta(hours=24):
        raise UpdateValidationError("Das Manifest liegt unplausibel weit in der Zukunft.")
    if manifest.expires_at <= moment:
        raise UpdateValidationError("Das Update-Manifest ist abgelaufen.")
    if manifest.min_updater_version > installed:
        raise UpdateValidationError("Dieses Update benoetigt zuerst eine neuere Updater-Version.")
    python_version = Version(".".join(map(str, sys.version_info[:3])))
    if not (manifest.python.minimum <= python_version < manifest.python.maximum_exclusive):
        raise UpdateValidationError("Die installierte Python-Version wird vom Update nicht unterstuetzt.")
    if manifest.release_sequence <= current_sequence:
        raise UpdateValidationError("Die Release-Sequenz wuerde einen Rollback ermoeglichen.")
    return True
