from __future__ import annotations

import argparse
import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIVATE_KEY = PROJECT_ROOT / "local-ai-transcriber.release-private-key.pem"
DEFAULT_PUBLIC_KEY = PROJECT_ROOT / "local-ai-transcriber.release-public-key.pem"


def generate_keypair(private_path: Path, public_path: Path) -> None:
    private_path = private_path.resolve()
    public_path = public_path.resolve()
    if private_path == public_path:
        raise ValueError("Privater und oeffentlicher Schluessel brauchen unterschiedliche Dateien.")
    existing = [path for path in (private_path, public_path) if path.exists()]
    if existing:
        raise FileExistsError(
            "Vorhandene Schluesseldateien werden nicht ueberschrieben: "
            + ", ".join(map(str, existing))
        )

    private_path.parent.mkdir(parents=True, exist_ok=True)
    public_path.parent.mkdir(parents=True, exist_ok=True)
    private_key = Ed25519PrivateKey.generate()
    private_bytes = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    public_bytes = private_key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    try:
        descriptor = os.open(private_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(private_bytes)
        os.chmod(private_path, 0o600)
        descriptor = os.open(public_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(public_bytes)
    except Exception:
        private_path.unlink(missing_ok=True)
        public_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate an Ed25519 release signing key pair.")
    parser.add_argument("--private-key", type=Path, default=DEFAULT_PRIVATE_KEY)
    parser.add_argument("--public-key", type=Path, default=DEFAULT_PUBLIC_KEY)
    args = parser.parse_args()
    generate_keypair(args.private_key, args.public_key)
    print(f"Privater Release-Schluessel: {args.private_key.resolve()}")
    print(f"Oeffentlicher Release-Schluessel: {args.public_key.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
