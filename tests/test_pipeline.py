from __future__ import annotations

import threading
import weakref
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from transcriber_app.errors import TranscriberUserError
from transcriber_app.ffmpeg_tools import AudioChunk
from transcriber_app.pipeline import (
    TranscriptionOptions,
    transcribe_media,
    validate_input_media,
)

from helpers import WorkspaceTempDir


class FakeModel:
    def __init__(self, *, rows=None, error: Exception | None = None) -> None:
        self.rows = (
            [(0.0, 1.25, "Hallo aus dem Diktiergeraet.")] if rows is None else rows
        )
        self.error = error
        self.calls: list[tuple[tuple, dict]] = []

    def transcribe(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error:
            raise self.error
        segments = [
            SimpleNamespace(start=start, end=end, text=text)
            for start, end, text in self.rows
        ]
        info = SimpleNamespace(language="de", language_probability=0.97)
        return segments, info


def loaded_model(model: FakeModel, *, device: str = "cpu", compute_type: str = "int8"):
    return SimpleNamespace(model=model, device=device, compute_type=compute_type)


def media_file(temp_dir, name="idee.mp3"):
    path = temp_dir / name
    path.write_bytes(b"fake media")
    return path


def patched_dependencies(chunks, model):
    return (
        patch("transcriber_app.pipeline.iter_audio_chunks", return_value=iter(chunks)),
        patch("transcriber_app.pipeline.load_asr_model", return_value=model),
    )


class PipelineValidationTests(TestCase):
    def test_audio_extensions_are_valid_inputs(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            for filename in ("dictation.mp3", "diary.wav"):
                with self.subTest(filename=filename):
                    validate_input_media(media_file(temp_dir, filename))

    def test_missing_input_file_is_user_error(self) -> None:
        with self.assertRaises(TranscriberUserError):
            validate_input_media("does-not-exist.mp3")

    def test_directory_input_is_user_error(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            with self.assertRaises(TranscriberUserError):
                validate_input_media(temp_dir)

    def test_unknown_extension_is_allowed_for_ffmpeg_flexibility(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            validate_input_media(media_file(temp_dir, "recorder-export.weird"))

    def test_invalid_options_fail_before_external_work(self) -> None:
        invalid_options = [
            TranscriptionOptions(quality_profile="Unbekannter Modus"),
            TranscriptionOptions(chunk_seconds=0),
            TranscriptionOptions(chunk_seconds=True),
            TranscriptionOptions(chunk_seconds=6 * 60 * 60 + 1),
            TranscriptionOptions(language_code=""),
        ]
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir)
            for options in invalid_options:
                with self.subTest(options=options), patch(
                    "transcriber_app.pipeline.iter_audio_chunks"
                ) as chunks_mock:
                    with self.assertRaises(TranscriberUserError):
                        transcribe_media(media_path, options, progress=lambda _: None)
                    chunks_mock.assert_not_called()


class PipelineTranscriptionTests(TestCase):
    def test_normal_run_validates_the_model_once_before_loading(self) -> None:
        with WorkspaceTempDir() as root:
            media = media_file(root)
            with (
                patch("transcriber_app.pipeline.iter_audio_chunks", return_value=[AudioChunk(media, 0, 1)]),
                patch("transcriber_app.model_manager._invalid_model_files", return_value=[]) as validate,
                patch("transcriber_app.pipeline.DEFAULT_MODEL_DIR", root),
                patch("transcriber_app.model_manager._import_whisper_model",
                      return_value=lambda *args, **kwargs: FakeModel()),
            ):
                transcribe_media(media, TranscriptionOptions(prefer_gpu=False), progress=lambda _: None)
            validate.assert_called_once_with(root)

    def test_writes_utf8_timestamped_transcript_and_passes_profile_options(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir, "tagebuch.mp3")
            chunk = AudioChunk(temp_dir / "chunk.wav", 10.0, 2.0)
            model = FakeModel(rows=[(0.0, 1.5, " Idee mit Umlauten. ")])
            messages: list[str] = []
            chunks_patch, load_patch = patched_dependencies(
                [chunk], loaded_model(model)
            )
            with chunks_patch, load_patch:
                result = transcribe_media(
                    media_path,
                    TranscriptionOptions(
                        output_dir=temp_dir,
                        prefer_gpu=False,
                        language_code="de",
                    ),
                    progress=messages.append,
                )

            self.assertEqual(result.device, "cpu")
            self.assertEqual(result.segments_written, 1)
            self.assertEqual(
                result.output_path.read_text(encoding="utf-8"),
                "[00:00:10 - 00:00:11.500] Idee mit Umlauten.\n",
            )
            args, kwargs = model.calls[0]
            self.assertEqual(args, (str(chunk.path),))
            self.assertEqual(kwargs["language"], "de")
            self.assertEqual(kwargs["beam_size"], 5)
            self.assertTrue(kwargs["vad_filter"])
            self.assertFalse(kwargs["word_timestamps"])
            self.assertTrue(any("Erkannte Sprache: de" in message for message in messages))

    def test_empty_transcript_is_valid_and_has_zero_segments(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir)
            model = loaded_model(FakeModel(rows=[]))
            chunks_patch, load_patch = patched_dependencies(
                [AudioChunk(temp_dir / "chunk.wav", 0, 1)], model
            )
            with chunks_patch, load_patch:
                result = transcribe_media(
                    media_path,
                    TranscriptionOptions(output_dir=temp_dir),
                    progress=lambda _: None,
                )
            self.assertEqual(result.segments_written, 0)
            self.assertEqual(result.output_path.read_text(encoding="utf-8"), "")

    def test_existing_transcript_is_never_overwritten(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir, "tagebuch.mp3")
            existing = temp_dir / "tagebuch_transcript.txt"
            existing.write_text("bestehend", encoding="utf-8")
            chunks_patch, load_patch = patched_dependencies(
                [AudioChunk(temp_dir / "chunk.wav", 0, 1)], loaded_model(FakeModel())
            )
            with chunks_patch, load_patch:
                result = transcribe_media(
                    media_path,
                    TranscriptionOptions(output_dir=temp_dir),
                    progress=lambda _: None,
                )
            self.assertEqual(existing.read_text(encoding="utf-8"), "bestehend")
            self.assertNotEqual(result.output_path, existing)

    def test_reservation_race_retries_without_overwrite(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir)
            raced = temp_dir / "raced.txt"
            raced.write_text("anderer Prozess", encoding="utf-8")
            free = temp_dir / "free.txt"
            chunks_patch, load_patch = patched_dependencies(
                [AudioChunk(temp_dir / "chunk.wav", 0, 1)], loaded_model(FakeModel())
            )
            with (
                chunks_patch,
                load_patch,
                patch(
                    "transcriber_app.pipeline.build_unique_output_path",
                    side_effect=[raced, free],
                ),
            ):
                result = transcribe_media(
                    media_path,
                    TranscriptionOptions(output_dir=temp_dir),
                    progress=lambda _: None,
                )
            self.assertEqual(raced.read_text(encoding="utf-8"), "anderer Prozess")
            self.assertEqual(result.output_path, free)

    def test_cuda_runtime_and_os_errors_retry_current_chunk_on_cpu(self) -> None:
        failures = [
            RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"),
            OSError("cudnn64_9.dll cannot be loaded"),
        ]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), WorkspaceTempDir() as temp_dir:
                media_path = media_file(temp_dir)
                load_calls: list[bool] = []

                def fake_load_asr_model(**kwargs):
                    load_calls.append(kwargs["prefer_gpu"])
                    if kwargs["prefer_gpu"]:
                        return loaded_model(
                            FakeModel(error=failure), device="cuda", compute_type="float16"
                        )
                    return loaded_model(FakeModel(rows=[(0, 2, "CPU erfolgreich")]))

                with (
                    patch(
                        "transcriber_app.pipeline.iter_audio_chunks",
                        return_value=iter([AudioChunk(temp_dir / "chunk.wav", 0, 1)]),
                    ),
                    patch(
                        "transcriber_app.pipeline.load_asr_model",
                        side_effect=fake_load_asr_model,
                    ),
                ):
                    result = transcribe_media(
                        media_path,
                        TranscriptionOptions(output_dir=temp_dir),
                        progress=lambda _: None,
                    )
                self.assertEqual(load_calls, [True, False])
                self.assertEqual(result.device, "cuda -> cpu")
                self.assertEqual(result.compute_type, "int8")

    def test_late_cuda_failure_releases_model_before_cpu_retry(self) -> None:
        class LateFailure:
            def transcribe(self, *args, **kwargs):
                def segments():
                    yield SimpleNamespace(start=0, end=1, text="GPU-Teilergebnis")
                    raise RuntimeError("CUDA runtime failed")
                return segments(), SimpleNamespace(language="de")

        with WorkspaceTempDir() as root:
            media = media_file(root)
            gpu_ref = None

            def load(**kwargs):
                nonlocal gpu_ref
                if kwargs["prefer_gpu"]:
                    model = LateFailure()
                    gpu_ref = weakref.ref(model)
                    return loaded_model(model, device="cuda")
                self.assertIsNone(gpu_ref())
                return loaded_model(FakeModel(rows=[(0, 1, "CPU-Ergebnis")]))

            with (
                patch("transcriber_app.pipeline.iter_audio_chunks", return_value=[AudioChunk(media, 0, 1)]),
                patch("transcriber_app.pipeline.load_asr_model", side_effect=load),
            ):
                result = transcribe_media(media, TranscriptionOptions(), progress=lambda _: None)
            self.assertEqual(result.output_path.read_text(encoding="utf-8"),
                             "[00:00:00 - 00:00:01] CPU-Ergebnis\n")

    def test_cpu_retry_memory_error_is_mapped_and_all_artifacts_are_rolled_back(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir)
            models = [
                loaded_model(
                    FakeModel(error=RuntimeError("cublas64_12.dll cannot be loaded")),
                    device="cuda",
                ),
                loaded_model(FakeModel(error=MemoryError("RAM voll"))),
            ]
            with (
                patch(
                    "transcriber_app.pipeline.iter_audio_chunks",
                    return_value=iter([AudioChunk(temp_dir / "chunk.wav", 0, 1)]),
                ),
                patch("transcriber_app.pipeline.load_asr_model", side_effect=models),
            ):
                with self.assertRaises(TranscriberUserError) as raised:
                    transcribe_media(
                        media_path,
                        TranscriptionOptions(output_dir=temp_dir),
                        progress=lambda _: None,
                    )
            self.assertIn("Arbeitsspeicher", str(raised.exception))
            self.assert_no_artifacts(temp_dir)

    def test_unknown_runtime_error_is_cleanly_mapped(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir)
            chunks_patch, load_patch = patched_dependencies(
                [AudioChunk(temp_dir / "chunk.wav", 0, 1)],
                loaded_model(FakeModel(error=RuntimeError("decoder kaputt"))),
            )
            with chunks_patch, load_patch:
                with self.assertRaises(TranscriberUserError) as raised:
                    transcribe_media(
                        media_path,
                        TranscriptionOptions(output_dir=temp_dir),
                        progress=lambda _: None,
                    )
            self.assertIn("Transkriptionsmodell", str(raised.exception))
            self.assertIn("decoder kaputt", str(raised.exception))
            self.assert_no_artifacts(temp_dir)

    def test_cancel_rolls_back_partial_target_and_work_directory(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir)
            cancel = threading.Event()
            model = FakeModel()

            def cancel_during_transcription(*args, **kwargs):
                cancel.set()
                return FakeModel.transcribe(model, *args, **kwargs)

            model.transcribe = cancel_during_transcription
            chunks_patch, load_patch = patched_dependencies(
                [AudioChunk(temp_dir / "chunk.wav", 0, 1)], loaded_model(model)
            )
            with chunks_patch, load_patch:
                with self.assertRaises(TranscriberUserError) as raised:
                    transcribe_media(
                        media_path,
                        TranscriptionOptions(output_dir=temp_dir),
                        progress=lambda _: None,
                        cancel_event=cancel,
                    )
            self.assertIn("abgebrochen", str(raised.exception))
            self.assert_no_artifacts(temp_dir)

    def test_commit_failure_removes_partial_and_reserved_target(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir)
            chunks_patch, load_patch = patched_dependencies(
                [AudioChunk(temp_dir / "chunk.wav", 0, 1)], loaded_model(FakeModel())
            )
            with chunks_patch, load_patch, patch(
                "transcriber_app.pipeline.os.replace", side_effect=PermissionError("gesperrt")
            ):
                with self.assertRaises(TranscriberUserError):
                    transcribe_media(
                        media_path,
                        TranscriptionOptions(output_dir=temp_dir),
                        progress=lambda _: None,
                    )
            self.assert_no_artifacts(temp_dir)

    def test_owned_chunks_are_removed_before_next_chunk_is_requested(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = media_file(temp_dir)
            deletion_observed: list[bool] = []

            def chunks(_media, work_dir, **_kwargs):
                first = work_dir / "audio_chunks" / "chunk_00000.wav"
                first.parent.mkdir()
                first.write_bytes(b"wav")
                yield AudioChunk(first, 0, 1)
                deletion_observed.append(not first.exists())
                second = first.with_name("chunk_00001.wav")
                second.write_bytes(b"wav")
                yield AudioChunk(second, 1, 1)

            with (
                patch("transcriber_app.pipeline.iter_audio_chunks", side_effect=chunks),
                patch(
                    "transcriber_app.pipeline.load_asr_model",
                    return_value=loaded_model(FakeModel()),
                ),
            ):
                result = transcribe_media(
                    media_path,
                    TranscriptionOptions(output_dir=temp_dir),
                    progress=lambda _: None,
                )
            self.assertEqual(result.segments_written, 2)
            self.assertEqual(deletion_observed, [True])
            self.assert_no_work_files(temp_dir)

    def assert_no_artifacts(self, temp_dir) -> None:
        self.assertEqual(list(temp_dir.glob("*_transcript*.txt")), [])
        self.assertEqual(list(temp_dir.glob(".*.partial")), [])
        self.assert_no_work_files(temp_dir)

    def assert_no_work_files(self, temp_dir) -> None:
        self.assertEqual(list(temp_dir.glob(".local_ai_transcriber_*")), [])
