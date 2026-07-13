from __future__ import annotations

import argparse
import base64
import re
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET = PROJECT_ROOT / "transcriber_app" / "release_config.py"
REPOSITORY_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
KEY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def load_public_key(path: Path) -> bytes:
    raw = path.read_bytes()
    try:
        key = serialization.load_pem_public_key(raw)
        if not isinstance(key, Ed25519PublicKey):
            raise ValueError("Der PEM-Schluessel ist kein Ed25519-Public-Key.")
        return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    except ValueError:
        try:
            decoded = base64.b64decode(raw.strip(), validate=True)
        except ValueError as exc:
            raise ValueError("Public Key muss Ed25519-PEM oder Base64-Rohformat sein.") from exc
        if len(decoded) != 32:
            raise ValueError("Der Ed25519-Public-Key muss genau 32 Byte besitzen.")
        return decoded


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed the production update trust anchor.")
    parser.add_argument("--repository", required=True, help="GitHub owner/repository")
    parser.add_argument("--key-id", required=True)
    parser.add_argument("--public-key", required=True, type=Path)
    parser.add_argument(
        "--additional-key",
        action="append",
        default=[],
        metavar="KEY_ID=PATH",
        help="Embed a successor key for rotation; may be repeated.",
    )
    args = parser.parse_args()
    if not REPOSITORY_RE.fullmatch(args.repository):
        parser.error("--repository muss owner/repository entsprechen")
    if not KEY_ID_RE.fullmatch(args.key_id):
        parser.error("--key-id ist ungueltig")
    keys = {args.key_id: base64.b64encode(load_public_key(args.public_key)).decode("ascii")}
    for item in args.additional_key:
        try:
            key_id, raw_path = item.split("=", 1)
        except ValueError:
            parser.error("--additional-key muss KEY_ID=PATH entsprechen")
        if not KEY_ID_RE.fullmatch(key_id) or key_id in keys:
            parser.error(f"Ungueltige oder doppelte Key-ID: {key_id}")
        keys[key_id] = base64.b64encode(load_public_key(Path(raw_path))).decode("ascii")
    key_literal = "{" + ", ".join(f"{key!r}: {keys[key]!r}" for key in sorted(keys)) + "}"
    content = f'''"""Build-time trust anchors for application updates."""

from types import MappingProxyType
from typing import Mapping

GITHUB_REPOSITORY = {args.repository!r}
TRUSTED_UPDATE_KEYS: Mapping[str, str] = MappingProxyType({key_literal})
UPDATE_CHANNEL = "stable"
'''
    TARGET.write_text(content, encoding="utf-8", newline="\n")
    print(f"Releasequelle eingebettet: {args.repository} / {args.key_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
