from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

from helpers import WorkspaceTempDir
from transcriber_app import win_launcher


class WinLauncherTests(TestCase):
    def test_log_uses_first_writable_candidate(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            expected_dir = temp_dir / "Local AI Transcriber" / "logs"
            with patch.object(win_launcher, "_candidate_log_dirs", return_value=[expected_dir]):
                log_path = win_launcher._prepare_log_path()

            self.assertEqual(log_path, expected_dir / win_launcher.LOG_FILE_NAME)
            self.assertTrue(expected_dir.is_dir())

    def test_unusable_primary_log_directory_falls_back(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            not_a_directory = temp_dir / "blocked"
            not_a_directory.write_text("file", encoding="utf-8")
            fallback = temp_dir / "fallback"
            with patch.object(
                win_launcher,
                "_candidate_log_dirs",
                return_value=[not_a_directory / "logs", fallback],
            ):
                log_path = win_launcher._prepare_log_path()

            self.assertEqual(log_path, fallback / win_launcher.LOG_FILE_NAME)
            self.assertTrue(log_path.is_file())

    def test_log_rotation_keeps_numbered_backup(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            log_path = temp_dir / win_launcher.LOG_FILE_NAME
            log_path.write_text("old", encoding="utf-8")
            with (
                patch.object(win_launcher, "MAX_LOG_BYTES", 1),
                patch.object(win_launcher, "_candidate_log_dirs", return_value=[temp_dir]),
            ):
                prepared = win_launcher._prepare_log_path()

            self.assertEqual(prepared, log_path)
            self.assertEqual(
                (temp_dir / f"{win_launcher.LOG_FILE_NAME}.1").read_text(encoding="utf-8"),
                "old",
            )

    def test_gui_failure_is_logged_and_shown(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            log_path = temp_dir / "start.log"

            def gui_main():
                raise RuntimeError("window failed")

            with patch.object(win_launcher, "_show_error") as show_error:
                result = win_launcher._run_gui(gui_main, log_path)

            self.assertEqual(result, 1)
            self.assertIn("RuntimeError: window failed", log_path.read_text(encoding="utf-8"))
            show_error.assert_called_once()

    def test_log_initialization_failure_returns_nonzero(self) -> None:
        with (
            patch.object(win_launcher, "_prepare_log_path", side_effect=OSError("denied")),
            patch.object(win_launcher, "_show_error") as show_error,
        ):
            result = win_launcher.main()

        self.assertEqual(result, 1)
        self.assertIn("initialisiert", show_error.call_args.args[0])
