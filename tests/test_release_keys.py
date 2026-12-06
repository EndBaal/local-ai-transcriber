from __future__ import annotations

import base64
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from scripts import build_update_release
from scripts.generate_release_keypair import generate_keypair
from tests.helpers import WorkspaceTempDir
from transcriber_app.release_config import GITHUB_REPOSITORY, TRUSTED_UPDATE_KEYS
from transcriber_app.update_manifest import (
    UpdateValidationError, validate_release_eligibility, verify_manifest_signature,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ReleaseKeyPairTests(TestCase):
    def test_signed_successor_built_with_defaults_accepts_original_updater(self) -> None:
        with WorkspaceTempDir("signed_successor") as root:
            private = root / "test-private.pem"
            public = root / "test-public.pem"
            generate_keypair(private, public)
            trusted = serialization.load_pem_public_key(public.read_bytes()).public_bytes(
                serialization.Encoding.Raw, serialization.PublicFormat.Raw
            )
            package = root / "source"
            package.mkdir()
            (package / "README.md").write_text("Temporary payload", encoding="utf-8")
            output = root / "release"
            argv = [
                "build_update_release", "--private-key", str(private), "--key-id", "test",
                "--sequence", "2", "--release-notes", str(package / "README.md"), "--output", str(output),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(build_update_release, "__version__", "0.4.0"),
                patch.object(build_update_release, "PROJECT_ROOT", package),
            ):
                self.assertEqual(build_update_release.main(), 0)
            manifest = verify_manifest_signature(
                (output / "update-manifest.json").read_bytes(),
                (output / "update-manifest.json.sig").read_bytes(),
                {"test": base64.b64encode(trusted).decode("ascii")},
            )
            self.assertTrue(validate_release_eligibility(
                manifest, current_version="0.3.0", current_sequence=1, release_tag="v0.4.0"
            ))
            with self.assertRaisesRegex(UpdateValidationError, "Updater-Version"):
                validate_release_eligibility(
                    manifest, current_version="0.2.0", current_sequence=1, release_tag="v0.4.0"
                )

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
