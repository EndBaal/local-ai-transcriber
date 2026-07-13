from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase

from transcriber_app.gui import UiEventKind, UpdateController
from transcriber_app.release_source import NoStableReleaseError


class FakeUpdateService:
    is_configured = True

    def __init__(self, *, candidate=None, error=None):
        self.candidate = candidate
        self.error = error
        self.prepared = []

    def check(self):
        if self.error:
            raise self.error
        return self.candidate

    def prepare(self, candidate, *, progress):
        progress("Download")
        self.prepared.append(candidate)
        return "candidate-path"


class UpdateControllerTests(TestCase):
    def test_check_emits_checking_and_available(self) -> None:
        candidate = SimpleNamespace()
        controller = UpdateController(service=FakeUpdateService(candidate=candidate))
        self.assertTrue(controller.check())
        self.assertEqual(controller.events.get(timeout=2).kind, UiEventKind.UPDATE_CHECKING)
        event = controller.events.get(timeout=2)
        self.assertEqual(event.kind, UiEventKind.UPDATE_AVAILABLE)
        self.assertIs(event.payload, candidate)

    def test_current_and_failure_are_distinct_nonfatal_events(self) -> None:
        current = UpdateController(service=FakeUpdateService())
        current.check()
        current.events.get(timeout=2)
        self.assertEqual(current.events.get(timeout=2).kind, UiEventKind.UPDATE_CURRENT)

        failed = UpdateController(service=FakeUpdateService(error=RuntimeError("offline")))
        failed.check()
        failed.events.get(timeout=2)
        event = failed.events.get(timeout=2)
        self.assertEqual(event.kind, UiEventKind.UPDATE_ERROR)
        self.assertIn("offline", event.payload)
        self.assertIn("RuntimeError", event.traceback_text)

    def test_missing_release_is_informational_without_traceback(self) -> None:
        controller = UpdateController(
            service=FakeUpdateService(error=NoStableReleaseError("Noch kein Release"))
        )
        controller.check()
        controller.events.get(timeout=2)
        event = controller.events.get(timeout=2)
        self.assertEqual(event.kind, UiEventKind.UPDATE_NO_RELEASE)
        self.assertEqual(event.payload, "Noch kein Release")
        self.assertIsNone(event.traceback_text)

    def test_prepare_reports_progress_and_ready_candidate(self) -> None:
        candidate = SimpleNamespace()
        service = FakeUpdateService(candidate=candidate)
        controller = UpdateController(service=service)
        self.assertTrue(controller.prepare(candidate))
        self.assertEqual(controller.events.get(timeout=2).kind, UiEventKind.UPDATE_PREPARING)
        self.assertEqual(controller.events.get(timeout=2).kind, UiEventKind.LOG)
        ready = controller.events.get(timeout=2)
        self.assertEqual(ready.kind, UiEventKind.UPDATE_READY)
        self.assertEqual(ready.payload, (candidate, "candidate-path"))
        self.assertEqual(service.prepared, [candidate])
        self.assertFalse(controller._worker.daemon)
