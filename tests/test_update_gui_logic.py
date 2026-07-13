from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from transcriber_app.gui import TranscriberGui


class UpdateGuiLifecycleTests(TestCase):
    def test_transcription_cannot_start_while_update_worker_is_busy(self) -> None:
        gui = object.__new__(TranscriberGui)
        gui._controller = SimpleNamespace(is_busy=False)
        gui._update_controller = SimpleNamespace(is_busy=True)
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
