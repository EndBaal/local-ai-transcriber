from __future__ import annotations

import tempfile
from pathlib import Path


class WorkspaceTempDir:
    def __init__(self, prefix: str = "unit_test") -> None:
        self._temporary_directory = tempfile.TemporaryDirectory(prefix=f"{prefix}_")
        self.path = Path(self._temporary_directory.name)

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, exc_type, exc, tb) -> None:
        self._temporary_directory.cleanup()
