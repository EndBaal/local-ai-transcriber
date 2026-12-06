from __future__ import annotations

import os
import runpy
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from helpers import WorkspaceTempDir
from transcriber_app import config
from transcriber_app.config import (
    DEFAULT_MODEL_REVISION,
    DEFAULT_QUALITY_PROFILE_ID,
    QUALITY_PROFILE_DEFINITIONS,
    QUALITY_PROFILE_LABELS,
    get_quality_profile,
    resolve_quality_profile_id,
)


class ConfigTests(TestCase):
    def test_model_path_override_skips_legacy_metadata(self) -> None:
        with (
            patch.dict(os.environ, {"TRANSCRIBER_MODEL_DIR": "chosen-model"}),
            patch.object(Path, "read_text", side_effect=AssertionError("unexpected legacy lookup")),
        ):
            settings = runpy.run_path(config.__file__)
        self.assertEqual(settings["DEFAULT_MODEL_DIR"], Path("chosen-model"))

    def test_import_survives_unreadable_legacy_metadata(self) -> None:
        with WorkspaceTempDir() as root:
            legacy = root / "models" / "faster-whisper-large-v3"
            cache = legacy / ".cache" / "huggingface" / "download"
            cache.mkdir(parents=True)
            versioned = root / "data" / "models" / f"faster-whisper-large-v3-{DEFAULT_MODEL_REVISION[:12]}"
            env = {
                "TRANSCRIBER_INSTALL_ROOT": str(root),
                "TRANSCRIBER_DATA_DIR": str(root / "data"),
            }
            for name in (legacy / "model_manifest.json", cache / "config.json.metadata"):
                name.write_bytes(b"\xff")
                with self.subTest(file=name.name), patch.dict(os.environ, env):
                    os.environ.pop("TRANSCRIBER_MODEL_DIR", None)
                    settings = runpy.run_path(config.__file__)
                    self.assertEqual(settings["DEFAULT_MODEL_DIR"], versioned)
                name.unlink()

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
