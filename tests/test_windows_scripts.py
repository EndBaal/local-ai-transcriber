from __future__ import annotations

import os
import shutil
import subprocess
import venv
from pathlib import Path
from unittest import TestCase, skipUnless

from tests.helpers import WorkspaceTempDir


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class WindowsScriptTests(TestCase):
    @skipUnless(os.name == "nt", "Executes the Windows batch launcher")
    def test_batch_runs_the_selected_installation(self) -> None:
        with WorkspaceTempDir("batch launcher") as root:
            base = root / "base install"
            data = root / "user data"
            candidate = data / "versions" / "0.4.0"
            selected = root / "selected.txt"
            for install in (base, candidate):
                venv.EnvBuilder().create(install / ".venv")
                (install / "transcriber_app.py").write_text(
                    "from pathlib import Path\n"
                    "import os\n"
                    "Path(os.environ['SELECTION_FILE']).write_text(Path.cwd().name)\n",
                    encoding="utf-8",
                )
            shutil.copyfile(PROJECT_ROOT / "Start_Transcriber.bat", base / "Start_Transcriber.bat")
            env = dict(os.environ, TRANSCRIBER_DATA_DIR=str(data), SELECTION_FILE=str(selected))
            pointer = data / "current-version.txt"
            for version, expected in ((None, base), ("0.4.0", candidate), ("", base), ("0.5.0", base)):
                with self.subTest(version=version):
                    if version is not None:
                        pointer.write_text(version + "\n", encoding="utf-8")
                    env["APP_VERSION"] = "0.4.0" if version == "" else "0.8.0"
                    selected.unlink(missing_ok=True)
                    subprocess.run(
                        ["cmd.exe", "/d", "/c", "Start_Transcriber.bat"], cwd=base, env=env,
                        stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=30,
                    )
                    self.assertEqual(selected.read_text(), expected.name)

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
