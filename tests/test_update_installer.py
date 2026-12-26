from __future__ import annotations

import json
import os
import sysconfig
import uuid
import venv
from contextlib import ExitStack
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from tests.helpers import WorkspaceTempDir
from transcriber_app import update_installer, updater, win_launcher
from transcriber_app.file_lock import exclusive_file_lock, LockBusyError


class UpdateInstallerTests(TestCase):
    @skipUnless(os.name == "nt", "Executes the Windows venv pythonw launcher")
    def test_candidate_venv_reports_health_for_its_activation(self) -> None:
        with WorkspaceTempDir("candidate health") as root:
            candidate = root / "candidate"
            environment = candidate / ".venv"
            venv.EnvBuilder().create(environment)
            # Run the real startup path headlessly. Only the Tk mainloop is replaced.
            site = environment / "Lib" / "site-packages"
            (site / "sitecustomize.py").write_text(
                "import os, sys, time, types\n"
                "from pathlib import Path\n"
                "def gui_main(*, on_started):\n"
                "    from transcriber_app.file_lock import exclusive_file_lock\n"
                "    with exclusive_file_lock(Path('gui-running.lock')):\n"
                "        run(on_started)\n"
                "def run(on_started):\n"
                "    on_started()\n"
                "    deadline = time.monotonic() + 10\n"
                "    while not Path('finish').exists() and time.monotonic() < deadline:\n"
                "        time.sleep(0.05)\n"
                "sys.modules['transcriber_app.gui'] = types.SimpleNamespace(main=gui_main)\n",
                encoding="utf-8",
            )
            data = root / "data"
            search_path = os.pathsep.join((str(Path(__file__).resolve().parents[1]), sysconfig.get_path("purelib")))
            activation_id = uuid.uuid4()
            with (
                patch.dict(os.environ, {"TRANSCRIBER_DATA_DIR": str(data), "PYTHONPATH": search_path}),
                patch.object(updater, "UPDATE_HEALTH_FILE", data / "update-health.json"),
            ):
                process = update_installer._start_candidate(candidate, activation_id)
                try:
                    marker = updater.activation_health_file(activation_id)
                    self.assertTrue(update_installer._wait_for_health(process, win_launcher.__version__, marker, timeout=8))
                    self.assertFalse(updater.UPDATE_HEALTH_FILE.exists())
                    with self.assertRaises(LockBusyError), exclusive_file_lock(candidate / "gui-running.lock"):
                        self.fail("GUI did not hold its lock")
                    update_installer._stop_candidate(process)
                    with exclusive_file_lock(candidate / "gui-running.lock"):
                        pass
                finally:
                    (candidate / "finish").touch()
                    process.wait(timeout=15)
                self.assertIsNotNone(process.returncode)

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
                patch.object(updater, "UPDATE_HEALTH_FILE", root / "health.json"),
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
                patch.object(updater, "UPDATE_HEALTH_FILE", root / "health.json"),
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

            def finish_prior_activation(pid: int) -> None:
                current.write_text("0.3.1\n", encoding="utf-8")
                state.write_text('{"version":"0.3.1","release_sequence":1}\n', encoding="utf-8")

            with (
                patch.object(update_installer, "VERSIONS_DIR", versions),
                patch.object(update_installer, "CURRENT_VERSION_FILE", current),
                patch.object(update_installer, "UPDATE_STATE_FILE", state),
                patch.object(update_installer, "UPDATE_RESULT_FILE", result),
                patch.object(updater, "UPDATE_HEALTH_FILE", root / "health.json"),
                patch.object(update_installer, "APP_DATA_DIR", root),
                patch.object(update_installer, "_wait_for_process", side_effect=finish_prior_activation),
                patch.object(update_installer, "_start_candidate", return_value=process),
                patch.object(update_installer, "_wait_for_health", return_value=False),
                patch.object(update_installer, "_stop_candidate") as stop,
                patch.object(update_installer, "_restart_application") as restart,
                patch.object(update_installer.os, "name", "nt"),
            ):
                with self.assertRaisesRegex(update_installer.ActivationError, "Starttest"):
                    update_installer.activate(candidate, "0.4.0", 2, "a" * 64, 123)
            self.assertEqual(current.read_text().strip(), "0.3.1")
            self.assertEqual(json.loads(state.read_text())["version"], "0.3.1")
            self.assertEqual(json.loads(state.read_text())["release_sequence"], 1)
            self.assertEqual(json.loads(result.read_text())["status"], "error")
            stop.assert_called_once_with(process)
            restart.assert_called_once()

    def test_state_commit_failure_stops_healthy_candidate_before_restart(self) -> None:
        with WorkspaceTempDir("commit rollback") as root:
            current, state, result = root / "current", root / "state", root / "result"
            current.write_text("0.3.0", encoding="utf-8")
            old = b'{"version":"0.3.0","release_sequence":1}'
            state.write_bytes(old)
            write_json = update_installer._atomic_json
            actions = []

            def fail_commit(path, data):
                if path == state:
                    raise OSError("disk full")
                write_json(path, data)

            with (
                patch.object(update_installer, "APP_DATA_DIR", root),
                patch.object(updater, "UPDATE_HEALTH_FILE", root / "health.json"),
                patch.object(update_installer, "CURRENT_VERSION_FILE", current),
                patch.object(update_installer, "UPDATE_STATE_FILE", state),
                patch.object(update_installer, "UPDATE_RESULT_FILE", result),
                patch.object(update_installer, "_validate_candidate"),
                patch.object(update_installer, "_wait_for_process"),
                patch.object(update_installer, "_start_candidate"),
                patch.object(update_installer, "_wait_for_health", return_value=True),
                patch.object(update_installer, "_atomic_json", side_effect=fail_commit),
                patch.object(update_installer, "_stop_candidate", side_effect=lambda proc: actions.append("stop")),
                patch.object(update_installer, "_restart_application", side_effect=lambda: actions.append("restart")),
            ):
                with self.assertRaisesRegex(update_installer.ActivationError, "disk full"):
                    update_installer.activate(root / "0.4.0", "0.4.0", 2, "a" * 64, 123)
            self.assertEqual(actions, ["stop", "restart"])
            self.assertEqual(current.read_text().strip(), "0.3.0")
            self.assertEqual(state.read_bytes(), old)
            self.assertEqual(json.loads(result.read_text())["status"], "error")

    @skipUnless(os.name == "nt", "Windows blocks replacement of open files")
    def test_persistent_windows_locks_during_activation(self) -> None:
        for locked in ("current-version.txt", "update-state.json"):
            with self.subTest(locked=locked), WorkspaceTempDir("locked rollback") as root, ExitStack() as stack:
                current = root / "current-version.txt"
                state = root / "update-state.json"
                result = root / "result.json"
                current.write_bytes(b"0.3.1\n")
                old = b'{"version":"0.3.1","release_sequence":1}'
                state.write_bytes(old)
                pointer_locked = locked == current.name

                def check_health(*args):
                    self.assertEqual(current.read_text().strip(), "0.4.0")
                    stack.enter_context((root / locked).open("rb"))
                    return not pointer_locked

                with (
                    patch.multiple(update_installer, APP_DATA_DIR=root, CURRENT_VERSION_FILE=current,
                                   UPDATE_STATE_FILE=state, UPDATE_RESULT_FILE=result),
                    patch.object(updater, "UPDATE_HEALTH_FILE", root / "health.json"),
                    patch.object(update_installer, "_validate_candidate"),
                    patch.object(update_installer, "_wait_for_process"),
                    patch.object(update_installer, "_start_candidate"),
                    patch.object(update_installer, "_wait_for_health", side_effect=check_health),
                    patch.object(update_installer, "_stop_candidate") as stop,
                    patch.object(update_installer, "_restart_application") as restart,
                    patch.object(update_installer, "_show_success") as success,
                ):
                    with self.assertRaises(update_installer.ActivationError) as failure:
                        update_installer.activate(root / "0.4.0", "0.4.0", 2, "a" * 64, 123)
                stop.assert_called_once()
                success.assert_not_called()
                self.assertEqual(state.read_bytes(), old)
                report = json.loads(result.read_text(encoding="utf-8"))
                self.assertEqual(report["status"], "error")
                self.assertIn(str(failure.exception), report["message"])
                if pointer_locked:
                    restart.assert_not_called()
                    self.assertEqual(current.read_text().strip(), "0.4.0")
                    self.assertIn("Starttest", report["message"])
                    self.assertIn("Wiederherstellung", report["message"])
                else:
                    restart.assert_called_once()
                    self.assertEqual(current.read_text().strip(), "0.3.1")
                self.assertEqual(list(root.glob("*.tmp")), [])

    def test_failed_rollback_and_unwritable_report_never_restart(self) -> None:
        with WorkspaceTempDir("report failure") as root:
            current = root / "current-version.txt"
            state = root / "update-state.json"
            current.write_bytes(b"0.3.1\n")
            with (
                patch.multiple(update_installer, APP_DATA_DIR=root, CURRENT_VERSION_FILE=current,
                               UPDATE_STATE_FILE=state, UPDATE_RESULT_FILE=root / "result.json"),
                patch.object(updater, "UPDATE_HEALTH_FILE", root / "health.json"),
                patch.object(update_installer, "_validate_candidate"),
                patch.object(update_installer, "_wait_for_process"),
                patch.object(update_installer, "_start_candidate"),
                patch.object(update_installer, "_wait_for_health", return_value=False),
                patch.object(update_installer, "_stop_candidate"),
                patch.object(update_installer, "_restore_file", side_effect=[PermissionError("locked"), None]),
                patch.object(update_installer, "_atomic_json", side_effect=[OSError("disk full"), None]) as write,
                patch.object(update_installer, "_restart_application") as restart,
            ):
                with self.assertRaisesRegex(update_installer.ActivationError, "Starttest.*locked.*disk full"):
                    update_installer.activate(root / "0.4.0", "0.4.0", 2, "a" * 64, 123)
                write.assert_called_once()
                restart.assert_not_called()

    def test_cleanup_keeps_newer_preparations_and_unrelated_paths(self) -> None:
        with WorkspaceTempDir("prune versions") as root:
            for name in ("0.1.0", "0.3.0", "0.4.0", "0.5.0", "other"):
                (root / name).mkdir()
            with patch.object(update_installer, "VERSIONS_DIR", root):
                update_installer._prune_old_versions("0.4.0", "0.3.0")
            self.assertEqual({p.name for p in root.iterdir()}, {"0.3.0", "0.4.0", "0.5.0", "other"})

    def test_health_identifies_activation_and_living_interpreter(self) -> None:
        with WorkspaceTempDir("health_wait") as root:
            health = root / "health.json"
            activation_id = uuid.uuid4()
            process = Mock(pid=os.getpid())
            process.poll.return_value = None
            with (
                patch.object(updater, "UPDATE_HEALTH_FILE", health),
                patch.object(win_launcher, "__version__", "0.4.0"),
                patch.dict(os.environ, {"TRANSCRIBER_ACTIVATION_ID": str(activation_id)}),
            ):
                win_launcher._mark_update_healthy()
                marker = updater.activation_health_file(activation_id)
                self.assertTrue(update_installer._wait_for_health(process, "0.4.0", marker, timeout=0.1))
                for pid, status, path in (
                    (987654321, None, marker),
                    (os.getpid(), 1, marker),
                    (os.getpid(), None, updater.activation_health_file(uuid.uuid4())),
                ):
                    with self.subTest(pid=pid, status=status, path=path):
                        process.pid = pid
                        process.poll.return_value = status
                        self.assertFalse(update_installer._wait_for_health(process, "0.4.0", path, timeout=0.01))

    def test_superseded_activation_preserves_newer_installation(self) -> None:
        with WorkspaceTempDir("superseded") as root:
            current = root / "current"
            state = root / "state"
            current.write_text("0.5.0\n", encoding="utf-8")
            state.write_text('{"version":"0.5.0","release_sequence":3}', encoding="utf-8")
            with (
                patch.object(update_installer, "CURRENT_VERSION_FILE", current),
                patch.object(update_installer, "UPDATE_STATE_FILE", state),
                patch.object(update_installer, "APP_DATA_DIR", root),
                patch.object(update_installer, "_wait_for_process"),
                patch.object(update_installer, "_validate_candidate"),
                patch.object(update_installer, "_start_candidate") as start,
                patch.object(update_installer, "_restart_application") as restart,
                patch.object(updater, "UPDATE_HEALTH_FILE", root / "health"),
                patch.object(update_installer, "UPDATE_RESULT_FILE", root / "result"),
                patch.object(update_installer, "_wait_for_health", return_value=False),
            ):
                with self.assertRaises(update_installer.ActivationError):
                    update_installer.activate(root / "0.4.0", "0.4.0", 2, "a" * 64, 123)
                start.assert_not_called()
                restart.assert_not_called()
            self.assertEqual(current.read_text().strip(), "0.5.0")
            self.assertEqual(json.loads(state.read_text())["release_sequence"], 3)

    def test_conflicting_preparation_or_invalid_state_keeps_old_app_usable(self) -> None:
        with WorkspaceTempDir("activation preflight") as root:
            current = root / "current"
            current.write_text("0.3.0", encoding="utf-8")
            state = root / "state"
            result = root / "result"
            with (
                patch.object(update_installer, "APP_DATA_DIR", root),
                patch.object(update_installer, "CURRENT_VERSION_FILE", current),
                patch.object(update_installer, "UPDATE_STATE_FILE", state),
                patch.object(update_installer, "UPDATE_RESULT_FILE", result),
                patch.object(update_installer, "_wait_for_process"),
                patch.object(update_installer, "_start_candidate") as start,
                patch.object(update_installer, "_restart_application") as restart,
            ):
                with updater._exclusive_update_lock(root / "updates"):
                    with self.assertRaisesRegex(update_installer.ActivationError, "Updatevorbereitung"):
                        update_installer.activate(root / "0.4.0", "0.4.0", 2, "a" * 64, 123)
                state.write_bytes(b"{}")
                with self.assertRaisesRegex(update_installer.ActivationError, "Release-Sequenz"):
                    update_installer.activate(root / "0.4.0", "0.4.0", 2, "a" * 64, 123)
            self.assertEqual(current.read_text(), "0.3.0")
            self.assertEqual(state.read_bytes(), b"{}")
            self.assertEqual(json.loads(result.read_text())["status"], "error")
            self.assertEqual(restart.call_count, 2)
            start.assert_not_called()

    def test_activation_lock_is_exclusive_and_cleaned(self) -> None:
        with WorkspaceTempDir("activation_lock") as root:
            with patch.object(update_installer, "APP_DATA_DIR", root):
                with update_installer._activation_lock():
                    with self.assertRaisesRegex(update_installer.ActivationError, "andere"):
                        with update_installer._activation_lock():
                            pass
                if os.name == "nt":
                    self.assertFalse((root / "update-activation.lock").exists())

    def test_stale_activation_lock_is_recovered(self) -> None:
        with WorkspaceTempDir("stale_activation") as root:
            (root / "update-activation.lock").write_text("pid=999999999\n", encoding="ascii")
            with patch.object(update_installer, "APP_DATA_DIR", root):
                with update_installer._activation_lock():
                    self.assertTrue((root / "update-activation.lock").exists())
            if os.name == "nt":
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
