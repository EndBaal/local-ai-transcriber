from __future__ import annotations

import base64
import json
import sys
from datetime import datetime, timedelta, timezone
from unittest import TestCase

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from transcriber_app.update_manifest import (
    MANIFEST_DOMAIN,
    DuplicateJsonKeyError,
    UpdateValidationError,
    parse_manifest,
    validate_release_eligibility,
    verify_manifest_signature,
)


def manifest_data(**changes):
    now = datetime.now(timezone.utc)
    value = {
        "schema_version": 1,
        "signing_key_id": "test-2026",
        "release_sequence": 2,
        "version": "0.4.0",
        "channel": "stable",
        "published_at": (now - timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
        "expires_at": (now + timedelta(days=30)).isoformat().replace("+00:00", "Z"),
        "min_updater_version": "0.3.0",
        "artifact": {"name": "local-ai-transcriber-0.4.0.zip", "size": 123, "sha256": "a" * 64},
        "python": {
            "minimum": f"{sys.version_info.major}.{sys.version_info.minor}",
            "maximum_exclusive": f"{sys.version_info.major}.{sys.version_info.minor + 1}",
        },
        "model": {
            "repo_id": "Systran/faster-whisper-large-v3",
            "revision": "b" * 40,
        },
        "release_notes": "Sicherheits- und Komponentenupdates.",
    }
    value.update(changes)
    return value


def encoded_manifest(**changes) -> bytes:
    return (json.dumps(manifest_data(**changes), separators=(",", ":")) + "\n").encode()


class UpdateManifestTests(TestCase):
    def test_valid_manifest_and_signature_are_accepted(self) -> None:
        private = Ed25519PrivateKey.generate()
        public = private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        raw = encoded_manifest()
        signature = private.sign(MANIFEST_DOMAIN + raw)

        manifest = verify_manifest_signature(
            raw,
            base64.b64encode(signature),
            {"test-2026": base64.b64encode(public).decode()},
        )

        self.assertEqual(str(manifest.version), "0.4.0")
        self.assertEqual(manifest.artifact.size, 123)

    def test_one_byte_mutation_is_rejected(self) -> None:
        private = Ed25519PrivateKey.generate()
        public = private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        raw = encoded_manifest()
        signature = base64.b64encode(private.sign(MANIFEST_DOMAIN + raw))
        with self.assertRaisesRegex(UpdateValidationError, "Signatur"):
            verify_manifest_signature(
                raw.replace(b"0.4.0", b"0.5.0"),
                signature,
                {"test-2026": base64.b64encode(public).decode()},
            )

    def test_unknown_key_and_bad_base64_are_rejected(self) -> None:
        with self.assertRaisesRegex(UpdateValidationError, "unbekannten Schluessel"):
            verify_manifest_signature(encoded_manifest(), b"AA==", {})
        with self.assertRaisesRegex(UpdateValidationError, "Base64"):
            verify_manifest_signature(encoded_manifest(), b"%%%", {"test-2026": "%%%"})

    def test_duplicate_keys_are_rejected_at_every_depth(self) -> None:
        raw = encoded_manifest().replace(b'"size":123', b'"size":123,"size":124')
        with self.assertRaises(DuplicateJsonKeyError):
            parse_manifest(raw)

    def test_bom_oversize_and_unknown_fields_are_rejected(self) -> None:
        with self.assertRaisesRegex(UpdateValidationError, "BOM"):
            parse_manifest(b"\xef\xbb\xbf" + encoded_manifest())
        with self.assertRaisesRegex(UpdateValidationError, "zu gross"):
            parse_manifest(b" " * (64 * 1024 + 1))
        with self.assertRaisesRegex(UpdateValidationError, "unbekannt"):
            parse_manifest(encoded_manifest(extra=True))

    def test_schema_type_confusion_and_unsafe_artifact_are_rejected(self) -> None:
        with self.assertRaisesRegex(UpdateValidationError, "positive Ganzzahl"):
            parse_manifest(encoded_manifest(schema_version=True))
        artifact = manifest_data()["artifact"] | {"name": "../evil.zip"}
        with self.assertRaisesRegex(UpdateValidationError, "ZIP-Dateiname"):
            parse_manifest(encoded_manifest(artifact=artifact))

    def test_prerelease_bad_hash_and_non_commit_model_are_rejected(self) -> None:
        with self.assertRaisesRegex(UpdateValidationError, "Vorab"):
            parse_manifest(encoded_manifest(version="0.4.0rc1"))
        artifact = manifest_data()["artifact"] | {"sha256": "A" * 64}
        with self.assertRaisesRegex(UpdateValidationError, "sha256"):
            parse_manifest(encoded_manifest(artifact=artifact))
        model = manifest_data()["model"] | {"revision": "main"}
        with self.assertRaisesRegex(UpdateValidationError, "Commit-Hash"):
            parse_manifest(encoded_manifest(model=model))

    def test_release_eligibility_enforces_version_tag_expiry_and_sequence(self) -> None:
        manifest = parse_manifest(encoded_manifest())
        self.assertTrue(
            validate_release_eligibility(
                manifest, current_version="0.3.0", current_sequence=1, release_tag="v0.4.0"
            )
        )
        self.assertFalse(
            validate_release_eligibility(
                manifest, current_version="0.4.0", current_sequence=2, release_tag="v0.4.0"
            )
        )
        with self.assertRaisesRegex(UpdateValidationError, "Release-Tag"):
            validate_release_eligibility(
                manifest, current_version="0.3.0", current_sequence=1, release_tag="wrong"
            )
        with self.assertRaisesRegex(UpdateValidationError, "Rollback"):
            validate_release_eligibility(
                manifest, current_version="0.3.0", current_sequence=2, release_tag="v0.4.0"
            )
        with self.assertRaisesRegex(UpdateValidationError, "abgelaufen"):
            validate_release_eligibility(
                manifest,
                current_version="0.3.0",
                current_sequence=1,
                release_tag="v0.4.0",
                now=manifest.expires_at,
            )

    def test_manifest_rejects_malformed_types_ranges_and_timestamps(self) -> None:
        now = datetime.now(timezone.utc)
        cases = [
            ({"schema_version": 2}, "Manifestversion"),
            ({"signing_key_id": "bad key"}, "key_id"),
            ({"channel": "preview"}, "stabile"),
            ({"published_at": "2026-01-01"}, "UTC-Zeit"),
            ({"published_at": "not-a-dateZ"}, "ungueltig"),
            (
                {
                    "published_at": now.isoformat().replace("+00:00", "Z"),
                    "expires_at": (now - timedelta(days=1)).isoformat().replace("+00:00", "Z"),
                },
                "nach published",
            ),
            ({"artifact": "zip"}, "artifact muss"),
            ({"python": "3.12"}, "python muss"),
            ({"python": {"minimum": "3.12", "maximum_exclusive": "3.12"}}, "Versionsbereich"),
            ({"model": "model"}, "model muss"),
            ({"model": {"repo_id": "../bad", "revision": "b" * 40}}, "repo_id"),
        ]
        for changes, message in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(UpdateValidationError, message):
                parse_manifest(encoded_manifest(**changes))

    def test_future_incompatible_and_too_new_updater_are_rejected(self) -> None:
        future = datetime.now(timezone.utc) + timedelta(days=2)
        manifest = parse_manifest(
            encoded_manifest(published_at=future.isoformat().replace("+00:00", "Z"))
        )
        with self.assertRaisesRegex(UpdateValidationError, "Zukunft"):
            validate_release_eligibility(
                manifest, current_version="0.3.0", current_sequence=1, release_tag="v0.4.0"
            )
        too_new = parse_manifest(encoded_manifest(min_updater_version="9.0.0"))
        with self.assertRaisesRegex(UpdateValidationError, "neuere Updater"):
            validate_release_eligibility(
                too_new, current_version="0.3.0", current_sequence=1, release_tag="v0.4.0"
            )
        incompatible = {"minimum": "99.0", "maximum_exclusive": "100.0"}
        incompatible_manifest = parse_manifest(encoded_manifest(python=incompatible))
        with self.assertRaisesRegex(UpdateValidationError, "Python-Version"):
            validate_release_eligibility(
                incompatible_manifest,
                current_version="0.3.0",
                current_sequence=1,
                release_tag="v0.4.0",
            )

    def test_invalid_json_encoding_and_non_object_are_rejected(self) -> None:
        for raw, message in ((b"\xff", "UTF-8"), (b"{", "JSON"), (b"[]", "Objekt"), (b"", "leer")):
            with self.subTest(raw=raw), self.assertRaisesRegex(UpdateValidationError, message):
                parse_manifest(raw)
