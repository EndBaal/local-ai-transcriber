from __future__ import annotations

import base64
from pathlib import Path
from unittest import TestCase

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from scripts.generate_release_keypair import generate_keypair
from tests.helpers import WorkspaceTempDir
from transcriber_app.release_config import GITHUB_REPOSITORY, TRUSTED_UPDATE_KEYS


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ReleaseKeyPairTests(TestCase):
    def test_updater_uses_authoritative_public_repository(self) -> None:
        self.assertEqual(GITHUB_REPOSITORY, "EndBaal/local-ai-transcriber")

    def test_generated_ed25519_pair_signs_and_verifies(self) -> None:
        with WorkspaceTempDir("release_keys") as root:
            private_path = root / "signing.release-private-key.pem"
            public_path = root / "signing.release-public-key.pem"
            generate_keypair(private_path, public_path)

            private_key = serialization.load_pem_private_key(
                private_path.read_bytes(), password=None
            )
            public_key = serialization.load_pem_public_key(public_path.read_bytes())
            self.assertIsInstance(private_key, Ed25519PrivateKey)
            self.assertIsInstance(public_key, Ed25519PublicKey)
            signature = private_key.sign(b"release")
            public_key.verify(signature, b"release")

    def test_existing_key_files_are_never_overwritten(self) -> None:
        with WorkspaceTempDir("existing_release_keys") as root:
            private_path = root / "private.pem"
            public_path = root / "public.pem"
            private_path.write_bytes(b"keep-me")
            with self.assertRaises(FileExistsError):
                generate_keypair(private_path, public_path)
            self.assertEqual(private_path.read_bytes(), b"keep-me")
            self.assertFalse(public_path.exists())

    def test_private_and_public_paths_must_differ(self) -> None:
        with WorkspaceTempDir("same_release_key") as root:
            path = root / "same.pem"
            with self.assertRaises(ValueError):
                generate_keypair(path, path)

    def test_embedded_public_key_matches_local_public_pem(self) -> None:
        public_key = serialization.load_pem_public_key(
            (PROJECT_ROOT / "local-ai-transcriber.release-public-key.pem").read_bytes()
        )
        raw = public_key.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        self.assertEqual(
            base64.b64decode(TRUSTED_UPDATE_KEYS["local-2026-01"], validate=True), raw
        )

    def test_private_key_filename_is_explicitly_ignored(self) -> None:
        ignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("*.release-private-key.pem", ignore)
