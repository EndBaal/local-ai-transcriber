from __future__ import annotations

import stat
import zipfile
from pathlib import Path
from unittest import TestCase

from tests.helpers import WorkspaceTempDir
from transcriber_app.updater import UpdateError, _safe_member_path, safe_extract_zip


class SafeArchiveTests(TestCase):
    def _archive(self, root: Path, entries: dict[str, bytes]) -> Path:
        path = root / "update.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in entries.items():
                archive.writestr(name, data)
        return path

    def test_safe_files_are_extracted(self) -> None:
        with WorkspaceTempDir("update_zip") as root:
            archive = self._archive(root, {"transcriber_app/app.py": b"pass\n", "README.md": b"ok"})
            target = root / "target"
            safe_extract_zip(archive, target)
            self.assertEqual((target / "transcriber_app" / "app.py").read_bytes(), b"pass\n")

    def test_traversal_absolute_backslash_and_protected_paths_are_rejected(self) -> None:
        cases = ["../evil.py", "/absolute.py", ".venv/evil.py", "CON.txt"]
        for index, name in enumerate(cases):
            with self.subTest(name=name), WorkspaceTempDir(f"bad_zip_{index}") as root:
                archive = self._archive(root, {name: b"bad"})
                with self.assertRaises(UpdateError):
                    safe_extract_zip(archive, root / "target")
                self.assertFalse((root / "target").exists())
        with self.assertRaises(UpdateError):
            _safe_member_path("folder\\evil.py")

    def test_casefold_collisions_are_rejected(self) -> None:
        with WorkspaceTempDir("collision") as root:
            archive = self._archive(root, {"App/File.py": b"a", "app/file.py": b"b"})
            with self.assertRaisesRegex(UpdateError, "kollidierender"):
                safe_extract_zip(archive, root / "target")

    def test_symbolic_links_are_rejected(self) -> None:
        with WorkspaceTempDir("symlink") as root:
            archive_path = root / "update.zip"
            info = zipfile.ZipInfo("transcriber_app/link")
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(info, "target")
            with self.assertRaisesRegex(UpdateError, "Symbolische"):
                safe_extract_zip(archive_path, root / "target")
