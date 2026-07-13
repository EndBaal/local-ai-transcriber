from __future__ import annotations

from dataclasses import FrozenInstanceError
from unittest import TestCase

from transcriber_app.config import (
    DEFAULT_QUALITY_PROFILE_ID,
    QUALITY_PROFILE_DEFINITIONS,
    QUALITY_PROFILE_LABELS,
    get_quality_profile,
    resolve_quality_profile_id,
)


class ConfigTests(TestCase):
    def test_stable_quality_profile_ids_are_separate_from_labels(self) -> None:
        self.assertEqual(DEFAULT_QUALITY_PROFILE_ID, "best_quality")
        self.assertEqual(QUALITY_PROFILE_LABELS["best_quality"], "Beste Qualitaet")
        self.assertEqual(resolve_quality_profile_id("Beste Qualitaet"), "best_quality")
        self.assertEqual(resolve_quality_profile_id("best_quality"), "best_quality")

    def test_quality_profile_is_immutable_and_returns_fresh_kwargs(self) -> None:
        profile = QUALITY_PROFILE_DEFINITIONS["best_quality"]
        with self.assertRaises(FrozenInstanceError):
            profile.beam_size = 1  # type: ignore[misc]

        first = profile.as_transcribe_kwargs()
        second = profile.as_transcribe_kwargs()
        self.assertIsNot(first, second)
        self.assertIsNot(first["temperature"], second["temperature"])

    def test_unknown_profile_does_not_silently_fall_back(self) -> None:
        self.assertIsNone(get_quality_profile("unknown"))
