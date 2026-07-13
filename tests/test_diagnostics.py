from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from transcriber_app import env_report, smoke_checks


class EnvironmentReportTests(TestCase):
    def test_optional_gpu_and_model_are_warnings(self) -> None:
        gpu = SimpleNamespace(
            nvidia_detected=False,
            nvidia_summary="keine NVIDIA GPU",
            cuda_libraries_available=False,
            cuda_libraries_summary="keine CUDA DLLs",
            ctranslate2_cuda_available=False,
            ctranslate2_summary="CPU only",
        )
        with (
            patch.object(env_report, "check_ffmpeg_available", return_value=(True, "OK")),
            patch.object(env_report, "detect_gpu_status", return_value=gpu),
            patch.object(env_report, "model_files_present", return_value=False),
        ):
            diagnostics = env_report.collect_diagnostics()

        by_name = {item.name: item.status for item in diagnostics}
        self.assertEqual(by_name["FFmpeg"], env_report.DiagnosticStatus.PASS)
        self.assertEqual(by_name["NVIDIA"], env_report.DiagnosticStatus.WARN)
        self.assertEqual(by_name["Lokales ASR-Modell"], env_report.DiagnosticStatus.WARN)

    def test_require_gpu_promotes_missing_runtime_to_failure(self) -> None:
        gpu = SimpleNamespace(
            nvidia_detected=False,
            nvidia_summary="missing",
            cuda_libraries_available=False,
            cuda_libraries_summary="missing",
            ctranslate2_cuda_available=False,
            ctranslate2_summary="missing",
        )
        with (
            patch.object(env_report, "check_ffmpeg_available", return_value=(True, "OK")),
            patch.object(env_report, "detect_gpu_status", return_value=gpu),
            patch.object(env_report, "model_files_present", return_value=True),
        ):
            diagnostics = env_report.collect_diagnostics(require_gpu=True)

        gpu_items = [item for item in diagnostics if item.name in {"NVIDIA", "CUDA-DLLs", "CTranslate2 CUDA"}]
        self.assertTrue(gpu_items)
        self.assertTrue(all(item.status is env_report.DiagnosticStatus.FAIL for item in gpu_items))

    def test_main_returns_failure_only_for_fail_status(self) -> None:
        warning = env_report.Diagnostic("Optional", env_report.DiagnosticStatus.WARN, "missing")
        failure = env_report.Diagnostic("Required", env_report.DiagnosticStatus.FAIL, "missing")
        with patch.object(env_report, "collect_diagnostics", return_value=[warning]):
            with patch("sys.argv", ["env_report"]):
                self.assertEqual(env_report.main(), 0)
        with patch.object(env_report, "collect_diagnostics", return_value=[failure]):
            with patch("sys.argv", ["env_report"]):
                self.assertEqual(env_report.main(), 1)


class SmokeCheckStatusTests(TestCase):
    def test_warning_is_nonfatal_but_failure_is_not_ok(self) -> None:
        warning = smoke_checks.Check("Optional", smoke_checks.CheckStatus.WARN, "missing")
        failure = smoke_checks.Check("Required", smoke_checks.CheckStatus.FAIL, "missing")
        self.assertTrue(warning.ok)
        self.assertFalse(failure.ok)

    def test_main_exit_code_reflects_required_failures(self) -> None:
        warning = smoke_checks.Check("Optional", smoke_checks.CheckStatus.WARN, "missing")
        failure = smoke_checks.Check("Required", smoke_checks.CheckStatus.FAIL, "missing")
        with (
            patch.object(smoke_checks, "run_checks", return_value=[warning]),
            patch("sys.argv", ["smoke_checks"]),
        ):
            self.assertEqual(smoke_checks.main(), 0)
        with (
            patch.object(smoke_checks, "run_checks", return_value=[failure]),
            patch("sys.argv", ["smoke_checks"]),
        ):
            self.assertEqual(smoke_checks.main(), 1)
