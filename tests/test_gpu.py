from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import patch

from transcriber_app.gpu import (
    GpuStatus,
    _activate_cuda_runtime_dirs,
    _python_nvidia_runtime_dirs,
    _reset_gpu_state_for_tests,
    activate_cuda_runtime,
    configure_cuda_dll_directories,
    detect_gpu_status,
    discover_cuda_runtime,
)

from helpers import WorkspaceTempDir


DLL_NAMES = ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll")


def _write_runtime(directory) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for dll_name in DLL_NAMES:
        (directory / dll_name).write_bytes(b"placeholder")


class GpuTests(TestCase):
    def setUp(self) -> None:
        _reset_gpu_state_for_tests()

    def tearDown(self) -> None:
        _reset_gpu_state_for_tests()

    def test_cuda_dll_check_reports_missing_runtime(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            with patch("transcriber_app.gpu._candidate_cuda_dirs", return_value=[temp_dir]):
                ok, summary = configure_cuda_dll_directories()

        self.assertFalse(ok)
        self.assertIn("cublas64_12.dll", summary)

    def test_cuda_dll_check_accepts_required_runtime_files(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            _write_runtime(temp_dir)
            loaded_paths: list[str] = []

            with (
                patch("transcriber_app.gpu._candidate_cuda_dirs", return_value=[temp_dir]),
                patch("transcriber_app.gpu.os.add_dll_directory", return_value=object(), create=True),
                patch(
                    "transcriber_app.gpu.ctypes.WinDLL",
                    side_effect=lambda path: loaded_paths.append(path) or object(),
                ),
            ):
                ok, summary = configure_cuda_dll_directories()

        self.assertTrue(ok)
        self.assertIn("aktiviert", summary)
        self.assertEqual(len(loaded_paths), 3)
        self.assertTrue(all(os.path.isabs(path) for path in loaded_paths))

    def test_cuda_dll_check_rejects_files_that_are_not_loadable(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            _write_runtime(temp_dir)

            with (
                patch("transcriber_app.gpu._candidate_cuda_dirs", return_value=[temp_dir]),
                patch("transcriber_app.gpu.os.add_dll_directory", return_value=object(), create=True),
                patch("transcriber_app.gpu.ctypes.WinDLL", side_effect=OSError("cannot load")),
            ):
                ok, summary = configure_cuda_dll_directories()

        self.assertFalse(ok)
        self.assertIn("konnten aber nicht geladen werden", summary)

    def test_discovery_does_not_mix_independent_installations(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            first = temp_dir / "cuda-1"
            second = temp_dir / "cuda-2"
            first.mkdir()
            second.mkdir()
            (first / "cublas64_12.dll").write_bytes(b"x")
            (second / "cublasLt64_12.dll").write_bytes(b"x")
            (second / "cudnn64_9.dll").write_bytes(b"x")

            runtime, summary = discover_cuda_runtime([first, second])

        self.assertIsNone(runtime)
        self.assertIn("Fehlt", summary)

    def test_discovery_groups_pip_nvidia_subpackages_as_one_runtime(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            cublas = temp_dir / "site-packages" / "nvidia" / "cublas" / "bin"
            cudnn = temp_dir / "site-packages" / "nvidia" / "cudnn" / "bin"
            cublas.mkdir(parents=True)
            cudnn.mkdir(parents=True)
            (cublas / "cublas64_12.dll").write_bytes(b"x")
            (cublas / "cublasLt64_12.dll").write_bytes(b"x")
            (cudnn / "cudnn64_9.dll").write_bytes(b"x")

            runtime, _ = discover_cuda_runtime([cublas, cudnn])

        self.assertIsNotNone(runtime)
        self.assertEqual(set(runtime.directories), {cublas.resolve(), cudnn.resolve()})

    def test_activate_cuda_runtime_dirs_prepends_paths_for_dynamic_loaders(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            original_path = "C:\\Windows\\System32"
            with (
                patch.dict("transcriber_app.gpu.os.environ", {"PATH": original_path}, clear=False),
                patch("transcriber_app.gpu.os.add_dll_directory", return_value=object(), create=True),
            ):
                _activate_cuda_runtime_dirs({temp_dir})
                updated = os.environ["PATH"]

        self.assertTrue(updated.startswith(str(temp_dir.resolve())))
        self.assertIn(original_path, updated)

    def test_activation_is_idempotent_and_thread_safe(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            _write_runtime(temp_dir)
            runtime, _ = discover_cuda_runtime([temp_dir])
            self.assertIsNotNone(runtime)
            with (
                patch("transcriber_app.gpu.os.add_dll_directory", return_value=object(), create=True) as add,
                patch("transcriber_app.gpu.ctypes.WinDLL", return_value=object()) as load,
            ):
                with ThreadPoolExecutor(max_workers=4) as executor:
                    results = list(executor.map(lambda _: activate_cuda_runtime(runtime), range(8)))

        self.assertTrue(all(ok for ok, _ in results))
        self.assertEqual(add.call_count, 1)
        self.assertEqual(load.call_count, 3)

    def test_python_nvidia_runtime_dirs_finds_pip_runtime_dlls(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            site_packages = temp_dir / "site-packages"
            cublas_dir = site_packages / "nvidia" / "cublas" / "bin"
            cudnn_dir = site_packages / "nvidia" / "cudnn" / "bin"
            cublas_dir.mkdir(parents=True)
            cudnn_dir.mkdir(parents=True)
            (cublas_dir / "cublas64_12.dll").write_bytes(b"placeholder")
            (cudnn_dir / "cudnn64_9.dll").write_bytes(b"placeholder")

            with (
                patch("transcriber_app.gpu.site.getsitepackages", return_value=[str(site_packages)]),
                patch("transcriber_app.gpu.site.getusersitepackages", return_value=str(temp_dir / "user-site")),
            ):
                dirs = _python_nvidia_runtime_dirs()

        self.assertIn(cublas_dir.resolve(), dirs)
        self.assertIn(cudnn_dir.resolve(), dirs)

    def test_capability_decision_requires_all_three_signals(self) -> None:
        for nvidia in (False, True):
            for ctranslate2 in (False, True):
                for libraries in (False, True):
                    with self.subTest(nvidia=nvidia, ctranslate2=ctranslate2, libraries=libraries):
                        status = GpuStatus(
                            nvidia_detected=nvidia,
                            nvidia_summary="GPU",
                            ctranslate2_cuda_available=ctranslate2,
                            ctranslate2_summary="CT2",
                            cuda_libraries_available=libraries,
                            cuda_libraries_summary="DLL",
                        )
                        self.assertEqual(status.can_use_cuda, nvidia and ctranslate2 and libraries)

    def test_detection_is_cached_and_does_not_activate_runtime(self) -> None:
        with (
            patch("transcriber_app.gpu._detect_nvidia_smi", return_value=(True, "GPU")) as nvidia,
            patch("transcriber_app.gpu._detect_ctranslate2_cuda", return_value=(True, "CT2")) as ct2,
            patch("transcriber_app.gpu.discover_cuda_runtime", return_value=(object(), "DLL")) as discover,
            patch("transcriber_app.gpu.activate_cuda_runtime") as activate,
        ):
            first = detect_gpu_status()
            second = detect_gpu_status()
            refreshed = detect_gpu_status(force_refresh=True)

        self.assertIs(first, second)
        self.assertIsNot(first, refreshed)
        self.assertEqual(nvidia.call_count, 2)
        self.assertEqual(ct2.call_count, 2)
        self.assertEqual(discover.call_count, 2)
        activate.assert_not_called()
