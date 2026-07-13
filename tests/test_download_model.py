from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from helpers import WorkspaceTempDir
from transcriber_app.config import DEFAULT_MODEL_REVISION
from transcriber_app.download_model import (
    DOWNLOAD_REQUEST_FILENAME,
    _prepare_staging_dir,
    _publish_download,
    _snapshot_kwargs,
    main,
)


class DownloadModelTests(TestCase):
    def test_snapshot_kwargs_filters_parameters_without_typeerror_retry(self) -> None:
        def legacy_snapshot(repo_id, local_dir):
            return repo_id, local_dir

        kwargs = _snapshot_kwargs(
            legacy_snapshot,
            repo_id="repo",
            local_dir="target",
            revision="commit",
            resume_download=True,
        )

        self.assertEqual(kwargs, {"repo_id": "repo", "local_dir": "target"})

    def test_publish_download_replaces_incomplete_target(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            target = temp_dir / "model"
            staging = temp_dir / ".model.download"
            target.mkdir()
            staging.mkdir()
            (target / "incomplete.txt").write_text("old", encoding="utf-8")
            (staging / "model.bin").write_text("new", encoding="utf-8")

            _publish_download(staging, target)

            self.assertFalse(staging.exists())
            self.assertFalse((target / "incomplete.txt").exists())
            self.assertEqual((target / "model.bin").read_text(encoding="utf-8"), "new")
            self.assertFalse((temp_dir / ".model.previous").exists())

    def test_staging_is_reused_only_for_the_same_repository_revision(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            staging = temp_dir / ".model.download"
            _prepare_staging_dir(staging, repo_id="repo-a", revision="one")
            stale = staging / "stale.bin"
            stale.write_bytes(b"old")

            _prepare_staging_dir(staging, repo_id="repo-a", revision="one")
            self.assertTrue(stale.exists())

            _prepare_staging_dir(staging, repo_id="repo-b", revision="two")
            self.assertFalse(stale.exists())
            self.assertTrue((staging / DOWNLOAD_REQUEST_FILENAME).is_file())

    def test_main_skips_download_for_verified_model(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            target = temp_dir / "model"
            with (
                patch("transcriber_app.download_model.model_files_present", return_value=True),
                patch.object(sys, "argv", ["download_model", "--model-dir", str(target)]),
            ):
                self.assertEqual(main(), 0)

    def test_main_downloads_pinned_revision_to_staging_then_publishes(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            target = temp_dir / "model"
            snapshot = Mock(return_value=str(target))
            fake_hub = SimpleNamespace(snapshot_download=snapshot)
            with (
                patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                patch(
                    "transcriber_app.download_model.model_files_present",
                    side_effect=[False, False, True, True],
                ),
                patch(
                    "transcriber_app.download_model.build_model_file_inventory",
                    return_value={
                        "model.bin": {"size": 1, "sha256": "a" * 64}
                    },
                ),
                patch.object(
                    sys,
                    "argv",
                    ["download_model", "--model-dir", str(target)],
                ),
            ):
                result = main()

            self.assertEqual(result, 0)
            self.assertTrue(target.is_dir())
            self.assertIn(DEFAULT_MODEL_REVISION, (target / "model_manifest.json").read_text(encoding="utf-8"))
            kwargs = snapshot.call_args.kwargs
            self.assertEqual(kwargs["revision"], DEFAULT_MODEL_REVISION)
            self.assertEqual(
                Path(kwargs["local_dir"]), (temp_dir / ".model.download").resolve()
            )

    def test_main_rejects_download_that_fails_manifest_validation(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            target = temp_dir / "model"
            snapshot = Mock(return_value=str(target))
            with (
                patch.dict(
                    sys.modules,
                    {"huggingface_hub": SimpleNamespace(snapshot_download=snapshot)},
                ),
                patch(
                    "transcriber_app.download_model.model_files_present",
                    side_effect=[False, False, False],
                ),
                patch.object(
                    sys,
                    "argv",
                    ["download_model", "--model-dir", str(target)],
                ),
            ):
                self.assertEqual(main(), 4)

            self.assertFalse(target.exists())
            self.assertTrue((temp_dir / ".model.download").exists())

    def test_main_reports_missing_huggingface_dependency(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            with (
                patch.dict(sys.modules, {"huggingface_hub": None}),
                patch("transcriber_app.download_model.model_files_present", return_value=False),
                patch.object(
                    sys,
                    "argv",
                    ["download_model", "--model-dir", str(temp_dir / "model")],
                ),
            ):
                self.assertEqual(main(), 2)

    def test_main_rejects_parallel_download_for_same_target(self) -> None:
        with WorkspaceTempDir() as temp_dir:
            target = temp_dir / "model"
            lock_path = temp_dir / ".model.download.lock"
            lock_path.write_text("pid=123", encoding="utf-8")
            with (
                patch("transcriber_app.download_model.model_files_present", return_value=False),
                patch.object(
                    sys,
                    "argv",
                    ["download_model", "--model-dir", str(target)],
                ),
            ):
                self.assertEqual(main(), 6)

            self.assertTrue(lock_path.is_file())
