from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from packaging.version import Version


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from transcriber_app import __version__  # noqa: E402
from transcriber_app.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION  # noqa: E402
from transcriber_app.update_manifest import MANIFEST_DOMAIN, parse_manifest  # noqa: E402


ROOT_FILES = {
    ".gitignore", "README.md", "Start_Transcriber.bat", "Start_Transcriber.vbs",
    "constraints-windows.txt", "create_desktop_shortcut.ps1",
    "install_gpu_runtime_windows.ps1", "pyproject.toml", "requirements.txt",
    "run_transcriber.py", "setup_windows.ps1",
}
ROOT_DIRS = {"assets", "scripts", "transcriber_app"}


def iter_release_files():
    for name in sorted(ROOT_FILES):
        path = PROJECT_ROOT / name
        if path.is_file():
            yield path
    for name in sorted(ROOT_DIRS):
        for path in sorted((PROJECT_ROOT / name).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                prefix = path.read_bytes()[:4096]
                first_line = prefix.lstrip().splitlines()[0] if prefix.strip() else b""
                if first_line.startswith(b"-----BEGIN ") and b"PRIVATE KEY-----" in first_line:
                    raise ValueError(f"Moeglicher privater Schluessel im Releasebaum: {path}")
                yield path


def load_private_key(path: Path) -> Ed25519PrivateKey:
    key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Der Release-Schluessel muss ein Ed25519-Private-Key sein.")
    return key


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and sign immutable GitHub release assets.")
    parser.add_argument("--private-key", required=True, type=Path)
    parser.add_argument("--key-id", required=True)
    parser.add_argument("--sequence", required=True, type=int)
    parser.add_argument("--release-notes", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "release-assets")
    parser.add_argument("--expires-days", type=int, default=90)
    parser.add_argument(
        "--min-updater-version", default="0.3.0",
        help="Oldest compatible updater (manifest schema 1 was introduced in 0.3.0).",
    )
    args = parser.parse_args()
    if args.sequence <= 0 or not 1 <= args.expires_days <= 90:
        parser.error("Sequenz muss positiv, Ablaufzeit zwischen 1 und 90 Tagen sein.")
    try:
        minimum_updater = str(Version(args.min_updater_version))
    except Exception:
        parser.error("--min-updater-version ist ungueltig")
    private_key_path = args.private_key.resolve()
    if private_key_path.is_relative_to(PROJECT_ROOT.resolve()):
        relative_key = private_key_path.relative_to(PROJECT_ROOT.resolve())
        if relative_key.name in ROOT_FILES or relative_key.parts[0] in ROOT_DIRS:
            parser.error(
                "Der private Release-Schluessel liegt in einem paketierten Projektpfad."
            )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / f"local-ai-transcriber-{__version__}.zip"
    timestamp = (2020, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(artifact, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in iter_release_files():
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            info = zipfile.ZipInfo(relative, date_time=timestamp)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())
    now = datetime.now(timezone.utc).replace(microsecond=0)
    manifest_data = {
        "schema_version": 1,
        "signing_key_id": args.key_id,
        "release_sequence": args.sequence,
        "version": __version__,
        "channel": "stable",
        "published_at": now.isoformat().replace("+00:00", "Z"),
        "expires_at": (now + timedelta(days=args.expires_days)).isoformat().replace("+00:00", "Z"),
        "min_updater_version": minimum_updater,
        "artifact": {"name": artifact.name, "size": artifact.stat().st_size, "sha256": sha256(artifact)},
        "python": {"minimum": "3.10", "maximum_exclusive": "3.14"},
        "model": {"repo_id": DEFAULT_MODEL_ID, "revision": DEFAULT_MODEL_REVISION},
        "release_notes": args.release_notes.read_text(encoding="utf-8").strip(),
    }
    raw_manifest = (json.dumps(manifest_data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    parse_manifest(raw_manifest)
    manifest_path = output / "update-manifest.json"
    signature_path = output / "update-manifest.json.sig"
    manifest_path.write_bytes(raw_manifest)
    signature = load_private_key(private_key_path).sign(MANIFEST_DOMAIN + raw_manifest)
    signature_path.write_bytes(base64.b64encode(signature) + b"\n")
    print(f"Release v{__version__} vorbereitet: {output}")
    print("Diese drei Dateien als explizite Assets desselben unveraenderlichen GitHub Releases hochladen:")
    for path in (artifact, manifest_path, signature_path):
        print(f"- {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
