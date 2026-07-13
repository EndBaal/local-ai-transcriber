from __future__ import annotations

from pathlib import Path
from unittest import TestCase


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class WindowsScriptTests(TestCase):
    def test_setup_checks_environment_and_shortcut_exit_codes(self) -> None:
        script = (PROJECT_ROOT / "setup_windows.ps1").read_text(encoding="utf-8")
        self.assertIn('Invoke-Checked -File $VenvPython -Arguments @("-m", "transcriber_app.env_report")', script)
        self.assertIn('(Join-Path $InstallRoot "create_desktop_shortcut.ps1")', script)
        self.assertIn('current-version.txt', script)

    def test_gpu_setup_requires_working_gpu_after_install(self) -> None:
        script = (PROJECT_ROOT / "install_gpu_runtime_windows.ps1").read_text(encoding="utf-8")
        self.assertIn('"transcriber_app.env_report", "--require-gpu"', script)

    def test_windowless_launcher_reports_process_start_failure(self) -> None:
        script = (PROJECT_ROOT / "Start_Transcriber.vbs").read_text(encoding="utf-8")
        self.assertIn("On Error Resume Next", script)
        self.assertIn("If Err.Number <> 0 Then", script)
        self.assertIn("WScript.Quit 2", script)

    def test_launchers_use_version_pointer_and_fall_back_to_stable_root(self) -> None:
        vbs = (PROJECT_ROOT / "Start_Transcriber.vbs").read_text(encoding="utf-8")
        batch = (PROJECT_ROOT / "Start_Transcriber.bat").read_text(encoding="utf-8")
        self.assertIn("current-version.txt", vbs)
        self.assertIn("versionDir = scriptDir", vbs)
        self.assertIn("current-version.txt", batch)
        self.assertIn('set "APP_VERSION_ROOT=%~dp0"', batch)
