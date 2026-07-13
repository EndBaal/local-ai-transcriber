from __future__ import annotations

import json
import os
from unittest import TestCase
from unittest.mock import Mock, patch

from tests.helpers import WorkspaceTempDir
from transcriber_app import update_installer


class UpdateInstallerTests(TestCase):
    def test_activation_switches_pointer_and_records_success(self) -> None:
        with WorkspaceTempDir("activate") as root:
            versions = root / "versions"
            candidate = versions / "0.4.0"
            (candidate / ".venv" / "Scripts").mkdir(parents=True)
            (candidate / ".venv" / "Scripts" / "pythonw.exe").write_bytes(b"exe")
            (candidate / ".prepared-update.json").write_text(
                json.dumps({"version": "0.4.0", "release_sequence": 2, "artifact_sha256": "a" * 64}), encoding="utf-8"
            )
            current = root / "current-version.txt"
            state = root / "state.json"
            result = root / "result.json"
            with (
                patch.object(update_installer, "VERSIONS_DIR", versions),
                patch.object(update_installer, "CURRENT_VERSION_FILE", current),
                patch.object(update_installer, "UPDATE_STATE_FILE", state),
                patch.object(update_installer, "UPDATE_RESULT_FILE", result),
                patch.object(update_installer, "UPDATE_HEALTH_FILE", root / "health.json"),
                patch.object(update_installer, "APP_DATA_DIR", root),
                patch.object(update_installer, "_wait_for_process"),
                patch.object(update_installer, "_start_candidate"),
                patch.object(update_installer, "_wait_for_health", return_value=True),
                patch.object(update_installer, "_show_success"),
                patch.object(update_installer.os, "name", "nt"),
            ):
                update_installer.activate(candidate, "0.4.0", 2, "a" * 64, 123)

            self.assertEqual(current.read_text().strip(), "0.4.0")
            self.assertEqual(json.loads(state.read_text())["release_sequence"], 2)
            self.assertFalse(result.exists())

    def test_invalid_candidate_restores_previous_pointer_and_records_failure(self) -> None:
        with WorkspaceTempDir("rollback") as root:
            versions = root / "versions"
            candidate = versions / "0.4.0"
            candidate.mkdir(parents=True)
            current = root / "current-version.txt"
            current.write_text("0.3.0\n", encoding="utf-8")
            with (
                patch.object(update_installer, "VERSIONS_DIR", versions),
                patch.object(update_installer, "CURRENT_VERSION_FILE", current),
                patch.object(update_installer, "UPDATE_STATE_FILE", root / "state.json"),
                patch.object(update_installer, "UPDATE_RESULT_FILE", root / "result.json"),
                patch.object(update_installer, "UPDATE_HEALTH_FILE", root / "health.json"),
                patch.object(update_installer, "APP_DATA_DIR", root),
                patch.object(update_installer, "_wait_for_process"),
                patch.object(update_installer, "_restart_application"),
            ):
                with self.assertRaises(update_installer.ActivationError):
                    update_installer.activate(candidate, "0.4.0", 2, "a" * 64, 123)
            self.assertEqual(current.read_text().strip(), "0.3.0")
            self.assertEqual(json.loads((root / "result.json").read_text())["status"], "error")

    def test_failed_health_handshake_rolls_back_pointer_and_state(self) -> None:
        with WorkspaceTempDir("health_rollback") as root:
            versions = root / "versions"
            candidate = versions / "0.4.0"
            (candidate / ".venv" / "Scripts").mkdir(parents=True)
            (candidate / ".venv" / "Scripts" / "pythonw.exe").write_bytes(b"exe")
            (candidate / ".prepared-update.json").write_text(
                json.dumps(
                    {"version": "0.4.0", "release_sequence": 2, "artifact_sha256": "a" * 64}
                ),
                encoding="utf-8",
            )
            current = root / "current.txt"
            state = root / "state.json"
            result = root / "result.json"
            current.write_text("0.3.0\n", encoding="utf-8")
            state.write_text('{"version":"0.3.0","release_sequence":1}\n', encoding="utf-8")
            process = Mock()
            process.poll.return_value = None
            with (
                patch.object(update_installer, "VERSIONS_DIR", versions),
                patch.object(update_installer, "CURRENT_VERSION_FILE", current),
                patch.object(update_installer, "UPDATE_STATE_FILE", state),
                patch.object(update_installer, "UPDATE_RESULT_FILE", result),
                patch.object(update_installer, "UPDATE_HEALTH_FILE", root / "health.json"),
                patch.object(update_installer, "APP_DATA_DIR", root),
                patch.object(update_installer, "_wait_for_process"),
                patch.object(update_installer, "_start_candidate", return_value=process),
                patch.object(update_installer, "_wait_for_health", return_value=False),
                patch.object(update_installer, "_restart_application") as restart,
                patch.object(update_installer.os, "name", "nt"),
            ):
                with self.assertRaisesRegex(update_installer.ActivationError, "Starttest"):
                    update_installer.activate(candidate, "0.4.0", 2, "a" * 64, 123)
            self.assertEqual(current.read_text().strip(), "0.3.0")
            self.assertEqual(json.loads(state.read_text())["release_sequence"], 1)
            self.assertEqual(json.loads(result.read_text())["status"], "error")
            process.terminate.assert_called_once()
            restart.assert_called_once()

    def test_health_wait_accepts_only_matching_live_version(self) -> None:
        with WorkspaceTempDir("health_wait") as root:
            health = root / "health.json"
            process = Mock()
            process.poll.return_value = None
            health.write_text('{"version":"0.4.0"}', encoding="utf-8")
            with patch.object(update_installer, "UPDATE_HEALTH_FILE", health):
                self.assertTrue(update_installer._wait_for_health(process, "0.4.0", timeout=0.1))

    def test_activation_lock_is_exclusive_and_cleaned(self) -> None:
        with WorkspaceTempDir("activation_lock") as root:
            with patch.object(update_installer, "APP_DATA_DIR", root):
                with update_installer._activation_lock():
                    with self.assertRaisesRegex(update_installer.ActivationError, "andere"):
                        with update_installer._activation_lock():
                            pass
                self.assertFalse((root / "update-activation.lock").exists())

    def test_stale_activation_lock_is_recovered(self) -> None:
        with WorkspaceTempDir("stale_activation") as root:
            (root / "update-activation.lock").write_text("pid=999999999\n", encoding="ascii")
            with (
                patch.object(update_installer, "APP_DATA_DIR", root),
                patch.object(update_installer, "_process_is_running", return_value=False),
            ):
                with update_installer._activation_lock():
                    self.assertTrue((root / "update-activation.lock").exists())
            self.assertFalse((root / "update-activation.lock").exists())

    def test_wait_rejects_invalid_pid_and_polls_on_non_windows(self) -> None:
        with self.assertRaisesRegex(update_installer.ActivationError, "Prozess-ID"):
            update_installer._wait_for_process(0)
        with (
            patch.object(update_installer.os, "name", "posix"),
            patch.object(update_installer.os, "kill", side_effect=[None, OSError("gone")]) as kill,
            patch.object(update_installer.time, "sleep"),
        ):
            update_installer._wait_for_process(123, timeout=1)
        self.assertEqual(kill.call_count, 2)

    def test_candidate_outside_versions_and_marker_mismatch_are_rejected(self) -> None:
        with WorkspaceTempDir("candidate_validation") as root:
            versions = root / "versions"
            outside = root / "outside" / "0.4.0"
            outside.mkdir(parents=True)
            with patch.object(update_installer, "VERSIONS_DIR", versions):
                with self.assertRaisesRegex(update_installer.ActivationError, "ausserhalb"):
                    update_installer._validate_candidate(outside, "0.4.0", 2, "a" * 64)
                candidate = versions / "0.4.0"
                candidate.mkdir(parents=True)
                (candidate / ".prepared-update.json").write_text(
                    json.dumps({"version": "0.4.0", "release_sequence": 1, "artifact_sha256": "a" * 64}), encoding="utf-8"
                )
                with self.assertRaisesRegex(update_installer.ActivationError, "passt nicht"):
                    update_installer._validate_candidate(candidate, "0.4.0", 2, "a" * 64)

    def test_restart_uses_stable_bootstrap_on_windows(self) -> None:
        with WorkspaceTempDir("restart") as root:
            launcher = root / "Start_Transcriber.vbs"
            launcher.write_text("", encoding="utf-8")
            with (
                patch.object(update_installer, "INSTALL_ROOT", root),
                patch.object(update_installer.os, "name", "nt"),
                patch.object(update_installer.subprocess, "Popen") as popen,
            ):
                update_installer._restart_application()
            self.assertEqual(popen.call_args.args[0][0], "wscript.exe")

    def test_main_restarts_after_success_and_failure(self) -> None:
        arguments = [
            "update_installer", "--candidate", "candidate", "--version", "0.4.0",
            "--sequence", "2", "--artifact-sha256", "a" * 64, "--wait-pid", "123",
        ]
        with (
            patch.object(update_installer.sys, "argv", arguments),
            patch.object(update_installer, "activate"),
        ):
            self.assertEqual(update_installer.main(), 0)
        with (
            patch.object(update_installer.sys, "argv", arguments),
            patch.object(update_installer, "activate", side_effect=RuntimeError("failed")),
        ):
            self.assertEqual(update_installer.main(), 1)
