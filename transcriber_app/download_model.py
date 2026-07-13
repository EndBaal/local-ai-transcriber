from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .config import DEFAULT_MODEL_DIR, DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from .model_manager import (
    MODEL_MANIFEST_FILENAME,
    build_model_file_inventory,
    model_files_present,
)


DOWNLOAD_REQUEST_FILENAME = ".download_request.json"


class DownloadLockError(RuntimeError):
    pass


def _snapshot_kwargs(snapshot_download: object, **kwargs: object) -> dict[str, object]:
    """Pass compatibility options only when the installed hub version supports them."""

    try:
        parameters = inspect.signature(snapshot_download).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in parameters}


def _publish_download(staging_dir: Path, model_dir: Path) -> Path | None:
    """Publish a verified snapshot without exposing an incomplete target directory."""

    backup_dir = model_dir.with_name(f".{model_dir.name}.previous")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    target_existed = model_dir.exists()
    if target_existed:
        model_dir.rename(backup_dir)
    try:
        staging_dir.rename(model_dir)
    except Exception:
        if target_existed and backup_dir.exists() and not model_dir.exists():
            backup_dir.rename(model_dir)
        raise
    if backup_dir.exists():
        try:
            shutil.rmtree(backup_dir)
        except OSError:
            # The verified new target is already active. A locked backup must not
            # turn a successful publication into a false setup failure.
            return backup_dir
    return None


def _write_completion_manifest(
    model_dir: Path,
    *,
    repo_id: str,
    revision: str,
    inventory: dict[str, dict[str, int | str]] | None = None,
) -> None:
    (model_dir / MODEL_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "repo_id": repo_id,
                "revision": revision,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "files": inventory or build_model_file_inventory(model_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _cached_snapshot_revision(model_dir: Path) -> str | None:
    metadata = model_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        revision = metadata.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    return revision or None


def _cached_model_sha256(model_dir: Path) -> str | None:
    metadata = model_dir / ".cache" / "huggingface" / "download" / "model.bin.metadata"
    try:
        digest = metadata.read_text(encoding="utf-8").splitlines()[1].strip().lower()
    except (OSError, IndexError):
        return None
    if len(digest) == 64 and all(character in "0123456789abcdef" for character in digest):
        return digest
    return None


def _prepare_staging_dir(staging_dir: Path, *, repo_id: str, revision: str) -> None:
    request_path = staging_dir / DOWNLOAD_REQUEST_FILENAME
    expected = {"repo_id": repo_id, "revision": revision}
    current: object = None
    if request_path.is_file():
        try:
            current = json.loads(request_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            current = None
    if staging_dir.exists() and current != expected:
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    request_path.write_text(
        json.dumps(expected, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


@contextmanager
def _download_lock(model_dir: Path):
    lock_path = model_dir.with_name(f".{model_dir.name}.download.lock")
    try:
        file_descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise DownloadLockError(str(lock_path)) from exc
    try:
        os.write(
            file_descriptor,
            f"pid={os.getpid()}\nstarted={datetime.now(timezone.utc).isoformat()}\n".encode(
                "utf-8"
            ),
        )
        yield lock_path
    finally:
        os.close(file_descriptor)
        lock_path.unlink(missing_ok=True)


def _model_is_verified(model_dir: Path, args: argparse.Namespace) -> bool:
    return model_files_present(
        model_dir,
        require_completion_marker=True,
        expected_revision=args.revision,
        verify_hashes=True,
    )


def _run_locked_download(args: argparse.Namespace, model_dir: Path) -> int:
    if _model_is_verified(model_dir, args):
        print(f"Modell ist bereits lokal vorhanden: {model_dir}")
        return 0

    # Older installations predate model_manifest.json. If Hugging Face's local
    # metadata proves they already contain the requested immutable revision, add
    # the marker without downloading several gigabytes again.
    if (
        model_dir.is_dir()
        and model_files_present(model_dir)
        and _cached_snapshot_revision(model_dir) == args.revision
    ):
        try:
            inventory = build_model_file_inventory(model_dir)
            cached_hash = _cached_model_sha256(model_dir)
        except OSError as exc:
            print("Das vorhandene Modell konnte nicht als vollstaendig markiert werden.")
            print(exc)
            return 5
        if cached_hash and inventory["model.bin"]["sha256"] == cached_hash:
            try:
                _write_completion_manifest(
                    model_dir,
                    repo_id=args.model_id,
                    revision=args.revision,
                    inventory=inventory,
                )
            except OSError as exc:
                print("Das vorhandene Modell konnte nicht als vollstaendig markiert werden.")
                print(exc)
                return 5
            print(f"Vorhandenes Modell wurde verifiziert: {model_dir}")
            return 0
        print("Das vorhandene Modell ist beschaedigt und wird erneut heruntergeladen.")

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print("huggingface-hub ist nicht installiert. Bitte setup_windows.ps1 erneut ausfuehren.")
        print(exc)
        return 2

    print(f"Lade Modell herunter: {args.model_id}")
    print(f"Getestete Modellrevision: {args.revision}")
    print(f"Lokaler Speicherort: {model_dir}")
    print("Dieser Schritt kann je nach Internetverbindung lange dauern.")

    model_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = model_dir.with_name(f".{model_dir.name}.download")
    _prepare_staging_dir(
        staging_dir,
        repo_id=args.model_id,
        revision=args.revision,
    )
    (staging_dir / MODEL_MANIFEST_FILENAME).unlink(missing_ok=True)

    try:
        kwargs = _snapshot_kwargs(
            snapshot_download,
            repo_id=args.model_id,
            revision=args.revision,
            local_dir=str(staging_dir),
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        snapshot_download(**kwargs)
    except Exception as exc:
        print("Modell-Download fehlgeschlagen.")
        print(
            "Bitte Internetverbindung pruefen und setup_windows.ps1 erneut starten. "
            "Nach erfolgreichem Download laeuft die Kerntranskription offline."
        )
        print(exc)
        return 3

    if not model_files_present(staging_dir):
        print("Download abgeschlossen, aber erwartete Modelldateien wurden nicht gefunden.")
        return 4

    try:
        _write_completion_manifest(
            staging_dir,
            repo_id=args.model_id,
            revision=args.revision,
        )
        if not model_files_present(
            staging_dir,
            require_completion_marker=True,
            expected_revision=args.revision,
            verify_hashes=True,
        ):
            print("Das Abschlussmanifest des Modells ist ungueltig.")
            return 4
        leftover_backup = _publish_download(staging_dir, model_dir)
    except Exception as exc:
        print("Das vollstaendige Modell konnte nicht atomar bereitgestellt werden.")
        print(exc)
        return 5

    if leftover_backup is not None:
        print(f"Warnung: Alter Modell-Backupordner konnte nicht entfernt werden: {leftover_backup}")

    print("Modell ist lokal gespeichert und fuer Offline-Nutzung bereit.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local faster-whisper model.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--revision", default=DEFAULT_MODEL_REVISION)
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    if _model_is_verified(model_dir, args):
        print(f"Modell ist bereits lokal vorhanden: {model_dir}")
        return 0

    try:
        model_dir.parent.mkdir(parents=True, exist_ok=True)
        with _download_lock(model_dir):
            return _run_locked_download(args, model_dir)
    except DownloadLockError as exc:
        print("Ein anderer Modell-Download laeuft bereits.")
        print(f"Sperrdatei: {exc}")
        return 6
    except OSError as exc:
        print("Der Modell-Download konnte nicht sicher vorbereitet werden.")
        print(exc)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
