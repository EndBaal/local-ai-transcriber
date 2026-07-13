from __future__ import annotations

from datetime import datetime
from math import inf, nan
from pathlib import Path
from unittest import TestCase

from transcriber_app.formatting import build_unique_output_path, format_timestamp

from helpers import WorkspaceTempDir


class FormattingTests(TestCase):
    def test_timestamp_formatting_common_edges(self) -> None:
        cases = [
            (0, "00:00:00"),
            (-3, "00:00:00"),
            (65.25, "00:01:05.250"),
            (3661, "01:01:01"),
            (59.9996, "00:01:00"),
            (3723.5, "01:02:03.500"),
        ]

        for seconds, expected in cases:
            with self.subTest(seconds=seconds):
                self.assertEqual(format_timestamp(seconds), expected)

    def test_timestamp_rejects_non_finite_values(self) -> None:
        for seconds in (nan, inf, -inf):
            with self.subTest(seconds=seconds):
                with self.assertRaises(ValueError):
                    format_timestamp(seconds)

    def test_unique_output_path_prefers_plain_name_when_free(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            candidate = build_unique_output_path(Path("diary.mp3"), temp_dir)
            self.assertEqual(candidate, temp_dir / "diary_transcript.txt")

    def test_unique_output_path_avoids_existing_transcript(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            existing = temp_dir / "diary_transcript.txt"
            existing.write_text("existing", encoding="utf-8")

            candidate = build_unique_output_path(Path("diary.mp3"), temp_dir)

            self.assertNotEqual(candidate, existing)
            self.assertFalse(candidate.exists())
            self.assertTrue(candidate.name.startswith("diary_transcript_"))
            self.assertEqual(existing.read_text(encoding="utf-8"), "existing")

    def test_unique_output_path_uses_deterministic_counter_after_timestamp_collision(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            timestamp = datetime(2026, 7, 11, 12, 34, 56)
            (temp_dir / "diary_transcript.txt").write_text("base", encoding="utf-8")
            (temp_dir / "diary_transcript_20260711_123456.txt").write_text(
                "stamped", encoding="utf-8"
            )
            (temp_dir / "diary_transcript_20260711_123456_2.txt").write_text(
                "counter", encoding="utf-8"
            )

            candidate = build_unique_output_path(
                Path("diary.mp3"), temp_dir, timestamp=timestamp
            )

            self.assertEqual(
                candidate,
                temp_dir / "diary_transcript_20260711_123456_3.txt",
            )
