from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

from transcriber_app.errors import TranscriberUserError, TranscriptionCancelled
from transcriber_app.gui import TranscriptionController, UiEventKind
from transcriber_app.pipeline import TranscriptionOptions


def next_terminal_event(controller: TranscriptionController):
    while True:
        event = controller.events.get(timeout=2)
        if event.kind in {
            UiEventKind.DONE,
            UiEventKind.ERROR,
            UiEventKind.CANCELLED,
            UiEventKind.GPU_ERROR,
            UiEventKind.GPU_STATUS,
        }:
            return event


class TranscriptionControllerTests(TestCase):
    def test_worker_emits_typed_progress_and_result(self) -> None:
        received_cancel_event = None
        result = object()

        def transcriber(path, options, *, progress, cancel_event):
            nonlocal received_cancel_event
            self.assertEqual(path, Path("sample.mp3"))
            self.assertIsInstance(options, TranscriptionOptions)
            received_cancel_event = cancel_event
            progress("Fortschritt")
            return result

        controller = TranscriptionController(transcriber=transcriber)
        self.assertTrue(
            controller.start(Path("sample.mp3"), TranscriptionOptions(prefer_gpu=False))
        )
        progress_event = controller.events.get(timeout=2)
        done_event = controller.events.get(timeout=2)

        self.assertEqual(progress_event.kind, UiEventKind.LOG)
        self.assertEqual(progress_event.payload, "Fortschritt")
        self.assertEqual(done_event.kind, UiEventKind.DONE)
        self.assertIs(done_event.payload, result)
        self.assertIsInstance(received_cancel_event, threading.Event)

    def test_second_job_is_rejected_while_worker_is_running(self) -> None:
        release = threading.Event()

        def transcriber(_path, _options, *, progress):
            release.wait(2)
            return object()

        controller = TranscriptionController(transcriber=transcriber)
        options = TranscriptionOptions(prefer_gpu=False)
        self.assertTrue(controller.start(Path("first.mp3"), options))
        self.assertFalse(controller.start(Path("second.mp3"), options))
        release.set()
        self.assertEqual(next_terminal_event(controller).kind, UiEventKind.DONE)

    def test_cancel_event_is_forwarded_and_cancellation_is_distinct(self) -> None:
        entered = threading.Event()

        def transcriber(_path, _options, *, progress, cancel_event):
            entered.set()
            cancel_event.wait(2)
            raise TranscriptionCancelled("cancelled")

        controller = TranscriptionController(transcriber=transcriber)
        controller.start(Path("sample.mp3"), TranscriptionOptions(prefer_gpu=False))
        self.assertTrue(entered.wait(1))
        self.assertTrue(controller.cancel())

        event = next_terminal_event(controller)
        self.assertEqual(event.kind, UiEventKind.CANCELLED)
        self.assertIn("abgebrochen", event.payload)
        self.assertIn("TranscriptionCancelled", event.traceback_text)

    def test_user_error_contains_traceback_for_log(self) -> None:
        def transcriber(_path, _options, *, progress):
            raise TranscriberUserError("Lesbare Meldung", details="Ursache")

        controller = TranscriptionController(transcriber=transcriber)
        controller.start(Path("sample.mp3"), TranscriptionOptions(prefer_gpu=False))
        event = next_terminal_event(controller)

        self.assertEqual(event.kind, UiEventKind.ERROR)
        self.assertIn("Lesbare Meldung", event.payload)
        self.assertIn("TranscriberUserError", event.traceback_text)

    def test_gpu_detector_failure_is_visible_with_traceback(self) -> None:
        def detector():
            raise RuntimeError("probe failed")

        controller = TranscriptionController(gpu_detector=detector)
        self.assertTrue(controller.refresh_gpu_status())
        event = next_terminal_event(controller)

        self.assertEqual(event.kind, UiEventKind.GPU_ERROR)
        self.assertIn("probe failed", event.payload)
        self.assertIn("RuntimeError", event.traceback_text)

    def test_gpu_status_adds_cpu_fallback_hint(self) -> None:
        status = SimpleNamespace(
            user_summary="NVIDIA erkannt.",
            nvidia_detected=True,
            ctranslate2_cuda_available=False,
        )
        controller = TranscriptionController(gpu_detector=lambda: status)
        controller.refresh_gpu_status()
        event = next_terminal_event(controller)

        self.assertEqual(event.kind, UiEventKind.GPU_STATUS)
        self.assertIn("CPU-Fallback", event.payload)
