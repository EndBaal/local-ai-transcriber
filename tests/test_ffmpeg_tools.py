from __future__ import annotations

import io
import subprocess
import threading
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from transcriber_app.errors import TranscriberUserError
from transcriber_app.ffmpeg_tools import (
    _read_log_tail,
    _run_ffmpeg,
    extract_audio_chunks,
    iter_audio_chunks,
)

from helpers import WorkspaceTempDir


class FfmpegToolsTests(TestCase):
    def test_iter_audio_chunks_builds_precise_audio_command(self) -> None:
        captured: list[list[str]] = []
        with WorkspaceTempDir() as temp_dir:
            media_path = temp_dir / "dictation.mp3"
            media_path.write_bytes(b"fake mp3")

            def fake_run(command, **_kwargs):
                captured.append(command)
                if len(captured) == 1:
                    Path(command[-1]).write_bytes(b"wav")
                return 0, ""

            with (
                patch("transcriber_app.ffmpeg_tools.get_ffmpeg_exe", return_value="ffmpeg.exe"),
                patch("transcriber_app.ffmpeg_tools._run_ffmpeg", side_effect=fake_run),
                patch("transcriber_app.ffmpeg_tools._wav_duration_seconds", return_value=1.25),
            ):
                chunks = list(
                    iter_audio_chunks(
                        media_path,
                        temp_dir,
                        chunk_seconds=1800,
                        progress=lambda _: None,
                    )
                )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].offset_seconds, 0.0)
        command = captured[0]
        self.assertEqual(command[command.index("-i") + 1], str(media_path))
        self.assertEqual(command[command.index("-map") + 1], "0:a:0")
        self.assertEqual(command[command.index("-t") + 1], "1800")
        self.assertEqual(command[command.index("-ac") + 1], "1")
        self.assertEqual(command[command.index("-ar") + 1], "16000")
        self.assertLess(command.index("-ss"), command.index("-i"))

    def test_multiple_chunks_use_requested_timeline_without_duration_drift(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = temp_dir / "long.mp4"
            media_path.write_bytes(b"media")
            run_calls = 0

            def fake_run(command, **_kwargs):
                nonlocal run_calls
                run_calls += 1
                if run_calls <= 3:
                    Path(command[-1]).write_bytes(b"wav")
                return 0, ""

            with (
                patch("transcriber_app.ffmpeg_tools.get_ffmpeg_exe", return_value="ffmpeg"),
                patch("transcriber_app.ffmpeg_tools._run_ffmpeg", side_effect=fake_run),
                patch(
                    "transcriber_app.ffmpeg_tools._wav_duration_seconds",
                    side_effect=[9.9999375, 9.8, 2.5],
                ),
            ):
                chunks = list(iter_audio_chunks(media_path, temp_dir, chunk_seconds=10, progress=lambda _: None))
            self.assertEqual(run_calls, 4)
            self.assertEqual([chunk.offset_seconds for chunk in chunks], [0.0, 10.0, 20.0])
            self.assertEqual(
                [chunk.duration_seconds for chunk in chunks],
                [9.9999375, 9.8, 2.5],
            )

    def test_backward_compatible_eager_wrapper_returns_list(self) -> None:
        with WorkspaceTempDir() as temp_dir, patch(
            "transcriber_app.ffmpeg_tools.iter_audio_chunks", return_value=iter([])
        ) as iterator:
            result = extract_audio_chunks(
                temp_dir / "input.mp3",
                temp_dir,
                chunk_seconds=30,
                progress=lambda _: None,
            )
        self.assertEqual(result, [])
        iterator.assert_called_once()

    def test_missing_audio_stream_has_specific_user_message_and_bounded_details(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            media_path = temp_dir / "silent.mp4"
            media_path.write_bytes(b"video")
            details = "x" * 20_000 + " Stream map '0:a:0' matches no streams."
            with (
                patch("transcriber_app.ffmpeg_tools.get_ffmpeg_exe", return_value="ffmpeg"),
                patch("transcriber_app.ffmpeg_tools._run_ffmpeg", return_value=(1, details[-16384:])),
            ):
                with self.assertRaises(TranscriberUserError) as raised:
                    list(iter_audio_chunks(media_path, temp_dir, chunk_seconds=10, progress=lambda _: None))
        self.assertIn("keine Audiospur", str(raised.exception))
        self.assertLessEqual(len(raised.exception.details), 16384)

    def test_invalid_media_has_specific_user_message(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            with (
                patch("transcriber_app.ffmpeg_tools.get_ffmpeg_exe", return_value="ffmpeg"),
                patch(
                    "transcriber_app.ffmpeg_tools._run_ffmpeg",
                    return_value=(1, "Invalid data found when processing input"),
                ),
            ):
                with self.assertRaises(TranscriberUserError) as raised:
                    list(
                        iter_audio_chunks(
                            temp_dir / "broken.mp3",
                            temp_dir,
                            chunk_seconds=10,
                            progress=lambda _: None,
                        )
                    )
        self.assertIn("beschaedigt", str(raised.exception))

    def test_no_output_and_empty_audio_are_distinct_errors(self) -> None:
        for creates_file, duration, expected in [
            (False, 1.0, "keine Audiodatei"),
            (True, 0.0, "Audiospur ist leer"),
        ]:
            with self.subTest(expected=expected), WorkspaceTempDir() as temp_dir:
                def fake_run(command, **_kwargs):
                    if creates_file:
                        Path(command[-1]).write_bytes(b"wav")
                    return 0, ""

                with (
                    patch("transcriber_app.ffmpeg_tools.get_ffmpeg_exe", return_value="ffmpeg"),
                    patch("transcriber_app.ffmpeg_tools._run_ffmpeg", side_effect=fake_run),
                    patch("transcriber_app.ffmpeg_tools._wav_duration_seconds", return_value=duration),
                ):
                    with self.assertRaises(TranscriberUserError) as raised:
                        list(
                            iter_audio_chunks(
                                temp_dir / "input.mp3",
                                temp_dir,
                                chunk_seconds=10,
                                progress=lambda _: None,
                            )
                        )
                self.assertIn(expected, str(raised.exception))

    def test_corrupt_wav_is_removed_and_cleanly_mapped(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            def fake_run(command, **_kwargs):
                Path(command[-1]).write_bytes(b"not wav")
                return 0, ""

            with (
                patch("transcriber_app.ffmpeg_tools.get_ffmpeg_exe", return_value="ffmpeg"),
                patch("transcriber_app.ffmpeg_tools._run_ffmpeg", side_effect=fake_run),
                patch(
                    "transcriber_app.ffmpeg_tools._wav_duration_seconds",
                    side_effect=EOFError("truncated"),
                ),
            ):
                with self.assertRaises(TranscriberUserError) as raised:
                    list(
                        iter_audio_chunks(
                            temp_dir / "input.mp3",
                            temp_dir,
                            chunk_seconds=10,
                            progress=lambda _: None,
                        )
                    )
            self.assertIn("konnte nicht gelesen", str(raised.exception))
            self.assertEqual(list((temp_dir / "audio_chunks").glob("*.wav")), [])

    def test_invalid_chunk_lengths_are_rejected_before_ffmpeg_lookup(self) -> None:
        for value in (0, -1, True, 1.5, 6 * 60 * 60 + 1):
            with self.subTest(value=value), WorkspaceTempDir() as temp_dir, patch(
                "transcriber_app.ffmpeg_tools.get_ffmpeg_exe"
            ) as exe:
                with self.assertRaises(TranscriberUserError):
                    list(
                        iter_audio_chunks(
                            temp_dir / "input.mp3",
                            temp_dir,
                            chunk_seconds=value,
                            progress=lambda _: None,
                        )
                    )
                exe.assert_not_called()


class ManagedFfmpegProcessTests(TestCase):
    def test_pre_cancelled_run_never_starts_process(self) -> None:
        cancel = threading.Event()
        cancel.set()
        with patch("transcriber_app.ffmpeg_tools.subprocess.Popen") as popen:
            with self.assertRaises(TranscriberUserError):
                _run_ffmpeg(["ffmpeg"], cancel_event=cancel)
        popen.assert_not_called()

    def test_cancellation_terminates_running_process(self) -> None:
        process = Mock()
        process.poll.return_value = None
        process.wait.return_value = 0
        process.returncode = 0

        class CancelAfterStart:
            calls = 0

            def is_set(self):
                self.calls += 1
                return self.calls >= 3

        with (
            patch("transcriber_app.ffmpeg_tools.subprocess.Popen", return_value=process),
            patch("transcriber_app.ffmpeg_tools.time.sleep"),
        ):
            with self.assertRaises(TranscriberUserError) as raised:
                _run_ffmpeg(["ffmpeg"], cancel_event=CancelAfterStart())
        self.assertIn("abgebrochen", str(raised.exception))
        process.terminate.assert_called_once()

    def test_process_is_killed_if_graceful_termination_times_out(self) -> None:
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", 3), 0]
        process.returncode = 1

        class CancelSoon:
            calls = 0

            def is_set(self):
                self.calls += 1
                return self.calls >= 3

        with (
            patch("transcriber_app.ffmpeg_tools.subprocess.Popen", return_value=process),
            patch("transcriber_app.ffmpeg_tools.time.sleep"),
        ):
            with self.assertRaises(TranscriberUserError):
                _run_ffmpeg(["ffmpeg"], cancel_event=CancelSoon())
        process.kill.assert_called_once()

    def test_log_tail_is_strictly_bounded_and_utf8_safe(self) -> None:
        log = io.BytesIO(b"a" * 100 + "Fehler".encode("utf-8"))
        result = _read_log_tail(log, limit=10)
        self.assertLessEqual(len(result.encode("utf-8")), 12)
        self.assertTrue(result.endswith("Fehler"))
