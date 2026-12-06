from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from transcriber_app.gui import TranscriberGui, UiEvent, UiEventKind


class UpdateGuiLifecycleTests(TestCase):
    def make_gui(self) -> TranscriberGui:
        gui = object.__new__(TranscriberGui)
        gui.update_button = Mock()
        gui.start_button = Mock()
        gui.cancel_button = Mock()
        gui.progress = Mock()
        gui.status = Mock()
        gui._log = Mock()
        gui._controller = SimpleNamespace(is_busy=False)
        gui._transcribing = False
        gui._update_phase = None
        gui._manual_update_request = False
        return gui

    def test_missing_release_is_shown_as_information(self) -> None:
        gui = self.make_gui()
        gui._manual_update_request = True
        with patch("transcriber_app.gui.messagebox.showinfo") as info:
            gui._handle_event(UiEvent(UiEventKind.UPDATE_NO_RELEASE, "Noch kein Release"))
        gui.update_button.configure.assert_called_once_with(state="normal")
        gui.status.set.assert_called_once_with("Noch kein stabiles Update veroeffentlicht.")
        gui._log.assert_called_once_with("Noch kein Release")
        info.assert_called_once()
        self.assertFalse(gui._manual_update_request)

    def test_start_reenabled_after_both_operations_in_either_order(self) -> None:
        for update_result in (UiEventKind.UPDATE_CURRENT, UiEventKind.UPDATE_NO_RELEASE):
            for first, last in ((UiEventKind.CANCELLED, update_result),
                                (update_result, UiEventKind.CANCELLED)):
                with self.subTest(first=first, last=last):
                    gui = self.make_gui()
                    gui._transcribing = True
                    gui._handle_event(UiEvent(UiEventKind.UPDATE_CHECKING))
                    gui._handle_event(UiEvent(first))
                    expected = "normal" if first is UiEventKind.CANCELLED else "disabled"
                    self.assertEqual(gui.start_button.configure.call_args.kwargs["state"], expected)
                    gui._handle_event(UiEvent(last))
                    self.assertEqual(gui.start_button.configure.call_args.kwargs["state"], "normal")

    def test_automatic_check_allows_a_local_transcription_to_start(self) -> None:
        gui = self.make_gui()
        gui._controller = Mock(is_busy=False)
        gui._update_controller = Mock(is_busy=True)
        gui.video_path = Mock()
        gui.video_path.get.return_value = "aufnahme.wav"
        gui.output_dir = Mock()
        gui.output_dir.get.return_value = ""
        gui.quality = Mock()
        gui.language = Mock()

        gui._check_updates_automatically()
        gui._handle_event(UiEvent(UiEventKind.UPDATE_CHECKING))
        self.assertEqual(gui.start_button.configure.call_args.kwargs["state"], "normal")
        gui._start_transcription()
        gui._controller.start.assert_called_once()

    def test_failed_activation_helper_start_restores_controls(self) -> None:
        gui = self.make_gui()
        gui.destroy = Mock()
        gui._manual_update_request = True
        gui._handle_event(UiEvent(UiEventKind.UPDATE_PREPARING))
        with (
            patch("transcriber_app.gui.launch_activation_helper", side_effect=OSError("Startfehler")),
            patch("transcriber_app.gui.messagebox.showinfo"),
            patch("transcriber_app.gui.messagebox.showerror") as error,
        ):
            gui._handle_event(UiEvent(UiEventKind.UPDATE_READY, (SimpleNamespace(manifest=None), "stage")))
        self.assertIn("Startfehler", error.call_args.args[1])
        self.assertEqual(gui.start_button.configure.call_args.kwargs["state"], "normal")
        self.assertEqual(gui.update_button.configure.call_args.kwargs["state"], "normal")
        gui.destroy.assert_not_called()

    def test_transcription_cannot_start_during_preparation(self) -> None:
        gui = object.__new__(TranscriberGui)
        gui._controller = SimpleNamespace(is_busy=False)
        gui._update_controller = SimpleNamespace(is_busy=True)
        gui._update_phase = UiEventKind.UPDATE_PREPARING
        gui.video_path = Mock()
        with patch("transcriber_app.gui.messagebox.showinfo") as info:
            gui._start_transcription()
        info.assert_called_once()
        gui.video_path.get.assert_not_called()

    def test_window_cannot_close_during_update_preparation(self) -> None:
        gui = object.__new__(TranscriberGui)
        gui._closing = False
        gui._update_controller = SimpleNamespace(is_busy=True)
        gui.destroy = Mock()
        with patch("transcriber_app.gui.messagebox.showinfo") as info:
            gui._on_close()
        info.assert_called_once()
        gui.destroy.assert_not_called()
