from __future__ import annotations

import json
from unittest import TestCase
from unittest.mock import patch

from transcriber_app.errors import TranscriberUserError
from transcriber_app.gpu import GpuStatus
from transcriber_app.model_manager import (
    MODEL_MANIFEST_FILENAME,
    build_model_file_inventory,
    MODEL_FILE_REQUIREMENTS,
    is_cuda_runtime_error,
    load_asr_model,
    model_files_present,
    require_local_model,
)

from helpers import WorkspaceTempDir


def _write_complete_model(model_dir) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename, minimum_size in MODEL_FILE_REQUIREMENTS.items():
        path = model_dir / filename
        if filename.endswith(".json"):
            value = ["valid"] if filename == "vocabulary.json" else {"valid": True}
            path.write_text(json.dumps(value), encoding="utf-8")
        else:
            with path.open("wb") as file:
                file.truncate(minimum_size)


def _status(nvidia: bool, ctranslate2: bool, libraries: bool) -> GpuStatus:
    return GpuStatus(
        nvidia_detected=nvidia,
        nvidia_summary="GPU",
        ctranslate2_cuda_available=ctranslate2,
        ctranslate2_summary="CT2",
        cuda_libraries_available=libraries,
        cuda_libraries_summary="DLL",
    )


class ModelFilesTests(TestCase):
    def test_complete_manifest_is_accepted(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            self.assertTrue(model_files_present(temp_dir))

    def test_every_manifest_file_is_required(self) -> None:
        for missing in MODEL_FILE_REQUIREMENTS:
            with self.subTest(missing=missing), WorkspaceTempDir() as temp_dir:
                _write_complete_model(temp_dir)
                (temp_dir / missing).unlink()
                self.assertFalse(model_files_present(temp_dir))

    def test_directory_with_required_filename_is_not_accepted(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            (temp_dir / "tokenizer.json").unlink()
            (temp_dir / "tokenizer.json").mkdir()
            self.assertFalse(model_files_present(temp_dir))

    def test_truncated_model_binary_is_rejected(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            (temp_dir / "model.bin").write_bytes(b"x")
            self.assertFalse(model_files_present(temp_dir))

    def test_corrupt_or_empty_json_is_rejected(self) -> None:
        for content in ("{broken", "{}", "[]"):
            with self.subTest(content=content), WorkspaceTempDir() as temp_dir:
                _write_complete_model(temp_dir)
                (temp_dir / "vocabulary.json").write_text(content, encoding="utf-8")
                self.assertFalse(model_files_present(temp_dir))

    def test_require_local_model_lists_invalid_file(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            (temp_dir / "tokenizer.json").unlink()
            with self.assertRaises(TranscriberUserError) as raised:
                require_local_model(temp_dir)

        self.assertIn("tokenizer.json", raised.exception.details)

    def test_completion_marker_can_be_required_and_revision_checked(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            self.assertFalse(
                model_files_present(
                    temp_dir,
                    require_completion_marker=True,
                    expected_revision="expected",
                )
            )
            (temp_dir / MODEL_MANIFEST_FILENAME).write_text(
                json.dumps(
                    {
                        "repo_id": "repo",
                        "revision": "wrong",
                        "completed_at": "2026-07-11T00:00:00+00:00",
                        "files": build_model_file_inventory(temp_dir),
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(
                model_files_present(
                    temp_dir,
                    require_completion_marker=True,
                    expected_revision="expected",
                )
            )
            manifest = json.loads(
                (temp_dir / MODEL_MANIFEST_FILENAME).read_text(encoding="utf-8")
            )
            manifest["revision"] = "expected"
            (temp_dir / MODEL_MANIFEST_FILENAME).write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertTrue(
                model_files_present(
                    temp_dir,
                    require_completion_marker=True,
                    expected_revision="expected",
                )
            )


class ModelLoadingTests(TestCase):
    def test_prefer_gpu_false_skips_probe_and_loads_cpu(self) -> None:
        calls = []

        class Model:
            def __init__(self, *args, **kwargs):
                calls.append(kwargs)

        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            with (
                patch("transcriber_app.model_manager._import_whisper_model", return_value=Model),
                patch("transcriber_app.model_manager.detect_gpu_status") as detect,
            ):
                loaded = load_asr_model(model_dir=temp_dir, progress=lambda _: None, prefer_gpu=False)

        detect.assert_not_called()
        self.assertEqual(loaded.device, "cpu")
        self.assertEqual(calls[0]["compute_type"], "int8")

    def test_full_gpu_decision_matrix_controls_device(self) -> None:
        for nvidia in (False, True):
            for ctranslate2 in (False, True):
                for libraries in (False, True):
                    expected = "cuda" if nvidia and ctranslate2 and libraries else "cpu"
                    calls: list[str] = []

                    class Model:
                        def __init__(self, *args, **kwargs):
                            calls.append(kwargs["device"])

                    with self.subTest(nvidia=nvidia, ctranslate2=ctranslate2, libraries=libraries), WorkspaceTempDir() as temp_dir:
                        _write_complete_model(temp_dir)
                        with (
                            patch("transcriber_app.model_manager._import_whisper_model", return_value=Model),
                            patch(
                                "transcriber_app.model_manager.detect_gpu_status",
                                return_value=_status(nvidia, ctranslate2, libraries),
                            ),
                            patch(
                                "transcriber_app.model_manager.activate_cuda_runtime",
                                return_value=(True, "ok"),
                            ) as activate,
                        ):
                            loaded = load_asr_model(model_dir=temp_dir, progress=lambda _: None)

                    self.assertEqual(loaded.device, expected)
                    self.assertEqual(calls, [expected])
                    self.assertEqual(activate.called, expected == "cuda")

    def test_activation_failure_uses_cpu(self) -> None:
        calls: list[str] = []

        class Model:
            def __init__(self, *args, **kwargs):
                calls.append(kwargs["device"])

        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            with (
                patch("transcriber_app.model_manager._import_whisper_model", return_value=Model),
                patch("transcriber_app.model_manager.detect_gpu_status", return_value=_status(True, True, True)),
                patch(
                    "transcriber_app.model_manager.activate_cuda_runtime",
                    return_value=(False, "DLL defekt"),
                ),
            ):
                loaded = load_asr_model(model_dir=temp_dir, progress=lambda _: None)

        self.assertEqual(loaded.device, "cpu")
        self.assertEqual(calls, ["cpu"])
        self.assertIn("DLL defekt", loaded.gpu_summary)

    def test_gpu_load_failure_retries_once_on_cpu(self) -> None:
        calls: list[str] = []

        class Model:
            def __init__(self, *args, **kwargs):
                device = kwargs["device"]
                calls.append(device)
                if device == "cuda":
                    raise RuntimeError("CUDA initialization failed")

        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            with (
                patch("transcriber_app.model_manager._import_whisper_model", return_value=Model),
                patch("transcriber_app.model_manager.detect_gpu_status", return_value=_status(True, True, True)),
                patch("transcriber_app.model_manager.activate_cuda_runtime", return_value=(True, "ok")),
            ):
                loaded = load_asr_model(model_dir=temp_dir, progress=lambda _: None)

        self.assertEqual(loaded.device, "cpu")
        self.assertEqual(calls, ["cuda", "cpu"])

    def test_internal_type_error_is_not_retried_without_offline_guard(self) -> None:
        calls = []

        class Model:
            def __init__(self, *args, **kwargs):
                calls.append(kwargs)
                raise TypeError("internal constructor bug")

        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            with patch("transcriber_app.model_manager._import_whisper_model", return_value=Model):
                with self.assertRaises(TranscriberUserError):
                    load_asr_model(model_dir=temp_dir, progress=lambda _: None, prefer_gpu=False)

        self.assertEqual(len(calls), 1)
        self.assertIn("local_files_only", calls[0])

    def test_old_library_retries_only_unsupported_local_files_keyword(self) -> None:
        calls = []

        class Model:
            def __init__(self, *args, **kwargs):
                calls.append(kwargs)
                if "local_files_only" in kwargs:
                    raise TypeError("got an unexpected keyword argument 'local_files_only'")

        with WorkspaceTempDir() as temp_dir:
            _write_complete_model(temp_dir)
            with patch("transcriber_app.model_manager._import_whisper_model", return_value=Model):
                loaded = load_asr_model(model_dir=temp_dir, progress=lambda _: None, prefer_gpu=False)

        self.assertEqual(loaded.device, "cpu")
        self.assertEqual(len(calls), 2)
        self.assertNotIn("local_files_only", calls[1])

    def test_cuda_error_classification_is_specific(self) -> None:
        for message in ("CUDA out of memory", "cublas64_12.dll missing", "CTranslate2 failure"):
            with self.subTest(message=message):
                self.assertTrue(is_cuda_runtime_error(RuntimeError(message)))
        for message in ("failed to load model", "cannot be loaded", "out of memory"):
            with self.subTest(message=message):
                self.assertFalse(is_cuda_runtime_error(RuntimeError(message)))
