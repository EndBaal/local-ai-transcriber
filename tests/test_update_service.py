from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tests.helpers import WorkspaceTempDir
from transcriber_app.release_source import GitHubRelease, ReleaseAsset
from transcriber_app.update_manifest import MANIFEST_DOMAIN, parse_manifest
from transcriber_app.updater import (
    UpdateCandidate,
    UpdateError,
    UpdateService,
    _build_candidate_environment,
    _exclusive_update_lock,
    _run_checked,
    _verify_candidate_metadata,
    launch_activation_helper,
)


def make_archive(root: Path, version: str = "0.4.0") -> Path:
    archive = root / f"app-{version}.zip"
    files = {
        "pyproject.toml": b"[project]\n",
        "requirements.txt": b"packaging\n",
        "constraints-windows.txt": b"packaging==26.2\n",
        "transcriber_app/__init__.py": f'__version__ = "{version}"\n'.encode(),
        "transcriber_app/win_launcher.py": b"def main(): pass\n",
        "transcriber_app/config.py": (
            'DEFAULT_MODEL_ID = "Systran/faster-whisper-large-v3"\n'
            f'DEFAULT_MODEL_REVISION = "{"b" * 40}"\n'
        ).encode(),
    }
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for name, content in files.items():
            package.writestr(name, content)
    return archive


def make_manifest(artifact: Path, *, version: str = "0.4.0"):
    now = datetime.now(timezone.utc)
    data = {
        "schema_version": 1,
        "signing_key_id": "test",
        "release_sequence": 2,
        "version": version,
        "channel": "stable",
        "published_at": (now - timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
        "expires_at": (now + timedelta(days=10)).isoformat().replace("+00:00", "Z"),
        "min_updater_version": "0.3.0",
        "artifact": {
            "name": artifact.name,
            "size": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        },
        "python": {
            "minimum": f"{sys.version_info.major}.{sys.version_info.minor}",
            "maximum_exclusive": f"{sys.version_info.major}.{sys.version_info.minor + 1}",
        },
        "model": {"repo_id": "Systran/faster-whisper-large-v3", "revision": "b" * 40},
        "release_notes": "Update",
    }
    raw = (json.dumps(data) + "\n").encode()
    return raw, parse_manifest(raw)


class CopyTransport:
    def __init__(self, archive: Path) -> None:
        self.archive = archive

    def download(self, _url, *, destination, expected_size, headers):
        self.assert_size = expected_size
        destination.write_bytes(self.archive.read_bytes())


class FakeSource:
    def __init__(self, release, raw_manifest=b"", raw_signature=b"", archive=None):
        self.release = release
        self.raw_manifest = raw_manifest
        self.raw_signature = raw_signature
        self.transport = CopyTransport(archive) if archive else Mock()
        self.headers = {"User-Agent": "test"}

    def latest_stable(self):
        return self.release

    def fetch_small_asset(self, asset, *, maximum):
        return self.raw_manifest if asset.name.endswith(".json") else self.raw_signature


class UpdateServiceTests(TestCase):
    def test_unconfigured_service_fails_closed(self) -> None:
        service = UpdateService(repository="", trusted_keys={})
        self.assertFalse(service.is_configured)
        with self.assertRaisesRegex(UpdateError, "nicht aktiviert"):
            service.check()

    def test_signed_latest_release_is_selected(self) -> None:
        with WorkspaceTempDir("check") as root:
            archive = make_archive(root)
            raw, manifest = make_manifest(archive)
            private = Ed25519PrivateKey.generate()
            public = private.public_key().public_bytes(
                serialization.Encoding.Raw, serialization.PublicFormat.Raw
            )
            signature = base64.b64encode(private.sign(MANIFEST_DOMAIN + raw))
            base = "https://github.com/trusted/project/releases/download/v0.4.0/"
            assets = {
                "update-manifest.json": ReleaseAsset("update-manifest.json", base + "update-manifest.json", len(raw)),
                "update-manifest.json.sig": ReleaseAsset("update-manifest.json.sig", base + "update-manifest.json.sig", len(signature)),
                archive.name: ReleaseAsset(archive.name, base + archive.name, archive.stat().st_size),
            }
            source = FakeSource(GitHubRelease("v0.4.0", assets), raw, signature, archive)
            service = UpdateService(
                repository="trusted/project",
                trusted_keys={"test": base64.b64encode(public).decode()},
                source=source,
                current_version="0.3.0",
            )
            with patch("transcriber_app.updater._read_installed_sequence", return_value=1):
                candidate = service.check()
            self.assertEqual(candidate.manifest, manifest)
            self.assertEqual(candidate.artifact.name, archive.name)

    def test_prepare_downloads_verifies_extracts_and_publishes_candidate(self) -> None:
        with WorkspaceTempDir("prepare") as root:
            archive = make_archive(root)
            _, manifest = make_manifest(archive)
            asset = ReleaseAsset(archive.name, "https://github.com/x/y", archive.stat().st_size)
            release = GitHubRelease("v0.4.0", {archive.name: asset})
            source = FakeSource(release, archive=archive)
            service = UpdateService(
                repository="trusted/project",
                trusted_keys={"test": "unused"},
                source=source,
                update_dir=root / "updates",
                versions_dir=root / "versions",
            )
            messages = []
            with patch("transcriber_app.updater._build_candidate_environment"):
                result = service.prepare(UpdateCandidate(manifest, release, asset), progress=messages.append)
            self.assertEqual(result, root / "versions" / "0.4.0")
            self.assertTrue((result / ".prepared-update.json").is_file())
            self.assertIn("Updatepaket wird heruntergeladen...", messages)
            if os.name == "nt":
                self.assertFalse((root / "updates" / "prepare.lock").exists())

    def test_prepare_rejects_hash_mismatch_and_cleans_staging(self) -> None:
        with WorkspaceTempDir("bad_hash") as root:
            archive = make_archive(root)
            _, manifest = make_manifest(archive)
            object.__setattr__(manifest.artifact, "sha256", "0" * 64)
            asset = ReleaseAsset(archive.name, "https://github.com/x/y", archive.stat().st_size)
            release = GitHubRelease("v0.4.0", {archive.name: asset})
            service = UpdateService(
                repository="trusted/project", trusted_keys={"test": "x"},
                source=FakeSource(release, archive=archive), update_dir=root / "updates",
                versions_dir=root / "versions",
            )
            with self.assertRaisesRegex(UpdateError, "SHA-256"):
                service.prepare(UpdateCandidate(manifest, release, asset))
            self.assertEqual(list((root / "updates").glob("prepare-*")), [])

    def test_existing_candidate_is_always_rebuilt_from_verified_archive(self) -> None:
        with WorkspaceTempDir("reuse") as root:
            archive = make_archive(root)
            _, manifest = make_manifest(archive)
            asset = ReleaseAsset(archive.name, "https://github.com/x/y", archive.stat().st_size)
            release = GitHubRelease("v0.4.0", {archive.name: asset})
            service = UpdateService(
                repository="trusted/project", trusted_keys={"test": "x"},
                source=FakeSource(release, archive=archive), update_dir=root / "updates",
                versions_dir=root / "versions",
            )
            existing = root / "versions" / "0.4.0"
            existing.mkdir(parents=True)
            (existing / "stale.txt").write_text("stale", encoding="utf-8")
            with patch("transcriber_app.updater._build_candidate_environment"):
                self.assertEqual(service.prepare(UpdateCandidate(manifest, release, asset)), existing)
            self.assertFalse((existing / "stale.txt").exists())
            self.assertEqual(
                json.loads((existing / ".prepared-update.json").read_text())["artifact_sha256"],
                manifest.artifact.sha256,
            )

    def test_delayed_preparation_preserves_the_active_installation(self) -> None:
        with WorkspaceTempDir("active version") as root:
            archive = make_archive(root)
            _, manifest = make_manifest(archive)
            asset = ReleaseAsset(archive.name, "https://github.com/x/y", archive.stat().st_size)
            release = GitHubRelease("v0.4.0", {archive.name: asset})
            candidate = UpdateCandidate(manifest, release, asset)
            source = FakeSource(release)
            service = UpdateService(source=source, update_dir=root / "updates", versions_dir=root / "versions")
            active = root / "versions" / "0.4.0"
            active.mkdir(parents=True)
            marker = active / "in-use.txt"
            marker.write_text("active", encoding="utf-8")
            (root / "current-version.txt").write_text("0.4.0", encoding="utf-8")
            with self.assertRaisesRegex(UpdateError, "ueberholt"):
                service.prepare(candidate)
            source.transport.download.assert_not_called()
            self.assertEqual(marker.read_text(encoding="utf-8"), "active")

    def test_exclusive_lock_rejects_parallel_preparation(self) -> None:
        with WorkspaceTempDir("lock") as root:
            with _exclusive_update_lock(root):
                with self.assertRaisesRegex(UpdateError, "andere Updatevorbereitung"):
                    with _exclusive_update_lock(root):
                        pass

    def test_stale_prepare_lock_is_recovered(self) -> None:
        with WorkspaceTempDir("stale_prepare") as root:
            (root / "prepare.lock").write_text("pid=999999999\n", encoding="ascii")
            with _exclusive_update_lock(root):
                self.assertTrue((root / "prepare.lock").exists())
            with _exclusive_update_lock(root):
                self.assertTrue((root / "prepare.lock").exists())

    def test_candidate_environment_runs_venv_install_download_and_checks(self) -> None:
        with WorkspaceTempDir("environment") as root:
            commands = []

            def fake_run(command, *, cwd, progress, timeout=1800):
                commands.append((command, timeout))
                if command[1:3] == ["-m", "venv"]:
                    python = root / ".venv" / ("Scripts" if sys.platform == "win32" else "bin") / ("python.exe" if sys.platform == "win32" else "python")
                    python.parent.mkdir(parents=True)
                    python.write_bytes(b"python")

            with (
                patch("transcriber_app.updater._run_checked", side_effect=fake_run),
                patch("transcriber_app.updater._gpu_runtime_is_installed", return_value=False),
            ):
                _build_candidate_environment(root, progress=None)
            self.assertEqual(len(commands), 6)
            self.assertIn("transcriber_app.download_model", commands[4][0])
            self.assertEqual(commands[4][1], 4 * 60 * 60)

    def test_run_checked_maps_subprocess_failure_and_metadata_mismatch(self) -> None:
        failed = subprocess.CompletedProcess([], 2, stdout="out", stderr="err")
        with patch("transcriber_app.updater.subprocess.run", return_value=failed):
            with self.assertRaisesRegex(UpdateError, "out"):
                _run_checked(["tool"], cwd=Path.cwd(), progress=None)
        with WorkspaceTempDir("metadata") as root:
            (root / "transcriber_app").mkdir()
            (root / "transcriber_app" / "__init__.py").write_text('__version__ = "wrong"', encoding="utf-8")
            (root / "transcriber_app" / "config.py").write_text("", encoding="utf-8")
            archive = make_archive(root)
            _, manifest = make_manifest(archive)
            with self.assertRaisesRegex(UpdateError, "Paketversion"):
                _verify_candidate_metadata(root, manifest)

    def test_activation_helper_is_detached(self) -> None:
        with WorkspaceTempDir("helper") as root:
            archive = make_archive(root)
            _, manifest = make_manifest(archive)
            with patch("transcriber_app.updater.subprocess.Popen") as popen:
                launch_activation_helper(root / "candidate", manifest)
            command = popen.call_args.args[0]
            self.assertIn("transcriber_app.update_installer", command)
            self.assertIn("--wait-pid", command)
