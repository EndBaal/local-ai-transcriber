from __future__ import annotations

import hashlib
import importlib.metadata
import ctypes
import json
import os
import shutil
import subprocess
import sys
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable, Mapping

from packaging.version import Version

from . import __version__
from .config import APP_DATA_DIR, PROJECT_ROOT
from .release_config import GITHUB_REPOSITORY, TRUSTED_UPDATE_KEYS
from .release_source import GitHubRelease, GitHubReleaseSource, ReleaseAsset, ReleaseSourceError
from .update_manifest import (
    MANIFEST_NAME,
    MAX_MANIFEST_BYTES,
    SIGNATURE_NAME,
    UpdateManifest,
    UpdateValidationError,
    validate_release_eligibility,
    verify_manifest_signature,
)


UPDATE_DIR = APP_DATA_DIR / "updates"
VERSIONS_DIR = APP_DATA_DIR / "versions"
UPDATE_STATE_FILE = APP_DATA_DIR / "update-state.json"
UPDATE_RESULT_FILE = APP_DATA_DIR / "update-result.json"
UPDATE_HEALTH_FILE = APP_DATA_DIR / "update-health.json"
CURRENT_VERSION_FILE = APP_DATA_DIR / "current-version.txt"
MAX_ARCHIVE_FILES = 2000
MAX_EXTRACTED_BYTES = 1024 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200
_PROTECTED_TOP_LEVEL = {".git", ".venv", "models", "logs"}
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)
}
_GPU_RUNTIME_PACKAGES = ("nvidia-cublas-cu12", "nvidia-cudnn-cu12")


class UpdateError(RuntimeError):
    pass


@dataclass(frozen=True)
class UpdateCandidate:
    manifest: UpdateManifest
    release: GitHubRelease
    artifact: ReleaseAsset


def _read_installed_sequence(path: Path = UPDATE_STATE_FILE) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        sequence = data.get("release_sequence", 0)
        return sequence if isinstance(sequence, int) and not isinstance(sequence, bool) and sequence >= 0 else 0
    except (OSError, json.JSONDecodeError, AttributeError):
        return 0


class UpdateService:
    def __init__(
        self,
        *,
        repository: str = GITHUB_REPOSITORY,
        trusted_keys: Mapping[str, str] = TRUSTED_UPDATE_KEYS,
        source: GitHubReleaseSource | None = None,
        current_version: str = __version__,
        update_dir: Path = UPDATE_DIR,
        versions_dir: Path = VERSIONS_DIR,
    ) -> None:
        self.repository = repository
        self.trusted_keys = trusted_keys
        self.source = source
        self.current_version = current_version
        self.update_dir = Path(update_dir)
        self.versions_dir = Path(versions_dir)

    @property
    def is_configured(self) -> bool:
        return bool(self.repository and self.trusted_keys)

    def check(self) -> UpdateCandidate | None:
        if not self.is_configured:
            raise UpdateError(
                "Die verbindliche Releasequelle ist noch nicht aktiviert. "
                "GitHub-Repository und Release-Public-Key fehlen."
            )
        source = self.source or GitHubReleaseSource(self.repository)
        release = source.latest_stable()
        manifest_asset = release.require_asset(MANIFEST_NAME)
        signature_asset = release.require_asset(SIGNATURE_NAME)
        raw_manifest = source.fetch_small_asset(manifest_asset, maximum=MAX_MANIFEST_BYTES)
        raw_signature = source.fetch_small_asset(signature_asset, maximum=1024)
        manifest = verify_manifest_signature(raw_manifest, raw_signature, self.trusted_keys)
        available = validate_release_eligibility(
            manifest,
            current_version=self.current_version,
            current_sequence=_read_installed_sequence(),
            release_tag=release.tag_name,
        )
        artifact = release.require_asset(manifest.artifact.name)
        if artifact.size != manifest.artifact.size:
            raise UpdateError("Manifest und GitHub melden unterschiedliche Artefaktgroessen.")
        return UpdateCandidate(manifest, release, artifact) if available else None

    def prepare(
        self,
        candidate: UpdateCandidate,
        *,
        progress: Callable[[str], None] | None = None,
    ) -> Path:
        with _exclusive_update_lock(self.update_dir):
            return self._prepare_locked(candidate, progress=progress)

    def _prepare_locked(
        self,
        candidate: UpdateCandidate,
        *,
        progress: Callable[[str], None] | None = None,
    ) -> Path:
        source = self.source or GitHubReleaseSource(self.repository)
        version = str(candidate.manifest.version)
        work_dir = self.update_dir / f"prepare-{version}-{uuid.uuid4().hex}"
        archive = work_dir / candidate.artifact.name
        extracted = work_dir / "application"
        final_candidate = self.versions_dir / version
        work_dir.mkdir(parents=True, exist_ok=False)
        partial = archive.with_suffix(archive.suffix + ".partial")
        try:
            if progress:
                progress("Updatepaket wird heruntergeladen...")
            source.transport.download(
                candidate.artifact.url,
                destination=partial,
                expected_size=candidate.manifest.artifact.size,
                headers=source.headers,
            )
            digest = _sha256_file(partial)
            if digest != candidate.manifest.artifact.sha256:
                raise UpdateError("Die SHA-256-Pruefsumme des Updatepakets ist ungueltig.")
            partial.replace(archive)
            if progress:
                progress("Updatepaket wird sicher entpackt...")
            safe_extract_zip(archive, extracted)
            _validate_application_payload(extracted)
            _verify_candidate_metadata(extracted, candidate.manifest)
            self.versions_dir.mkdir(parents=True, exist_ok=True)
            if final_candidate.exists():
                shutil.rmtree(final_candidate)
            extracted.replace(final_candidate)
            if progress:
                progress("Neue, getrennte Python-Umgebung wird aufgebaut...")
            # A Python venv contains absolute script paths and must be created at
            # the exact location from which it will later run.
            _build_candidate_environment(final_candidate, progress=progress)
            _write_json_atomic(
                final_candidate / ".prepared-update.json",
                {
                    "version": version,
                    "release_sequence": candidate.manifest.release_sequence,
                    "artifact_sha256": digest,
                    "prepared_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            return final_candidate
        except Exception:
            if final_candidate.exists() and not (final_candidate / ".prepared-update.json").is_file():
                shutil.rmtree(final_candidate, ignore_errors=True)
            shutil.rmtree(work_dir, ignore_errors=True)
            raise
        finally:
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)


@contextmanager
def _exclusive_update_lock(update_dir: Path):
    update_dir.mkdir(parents=True, exist_ok=True)
    lock_path = update_dir / "prepare.lock"
    descriptor: int | None = None
    for attempt in range(2):
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError as exc:
            try:
                raw_pid = lock_path.read_text(encoding="ascii").splitlines()[0]
                owner_pid = int(raw_pid.removeprefix("pid="))
            except (OSError, ValueError, IndexError):
                owner_pid = -1
            if attempt == 0 and not _process_is_running(owner_pid):
                try:
                    lock_path.unlink()
                except FileNotFoundError:
                    pass
                continue
            raise UpdateError("Eine andere Updatevorbereitung laeuft bereits.") from exc
    if descriptor is None:
        raise UpdateError("Die Updatevorbereitung konnte nicht gesperrt werden.")
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        yield
    finally:
        os.close(descriptor)
        lock_path.unlink(missing_ok=True)


def _process_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member_path(name: str) -> PurePosixPath:
    if not name or "\\" in name or "\x00" in name or name.startswith(("/", "//")):
        raise UpdateError(f"Unsicherer ZIP-Pfad: {name!r}")
    if any(part in {"", ".", ".."} for part in name.split("/")):
        raise UpdateError(f"Unsicherer ZIP-Pfad: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise UpdateError(f"Unsicherer ZIP-Pfad: {name!r}")
    if any(":" in part or part.endswith((" ", ".")) for part in path.parts):
        raise UpdateError(f"Windows-inkompatibler ZIP-Pfad: {name!r}")
    for part in path.parts:
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED:
            raise UpdateError(f"Reservierter Windows-Dateiname im ZIP: {name!r}")
    if path.parts[0].casefold() in {item.casefold() for item in _PROTECTED_TOP_LEVEL}:
        raise UpdateError(f"Geschuetzter Pfad im Updatepaket: {name!r}")
    return path


def safe_extract_zip(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    seen: set[str] = set()
    total = 0
    try:
        with zipfile.ZipFile(archive) as package:
            infos = package.infolist()
            if not infos or len(infos) > MAX_ARCHIVE_FILES:
                raise UpdateError("Das Updatepaket enthaelt ungueltig viele Dateien.")
            for info in infos:
                path = _safe_member_path(info.filename.rstrip("/"))
                folded = str(path).casefold()
                if folded in seen:
                    raise UpdateError(f"Doppelter oder kollidierender ZIP-Pfad: {path}")
                seen.add(folded)
                mode = (info.external_attr >> 16) & 0xF000
                if mode == 0xA000:
                    raise UpdateError(f"Symbolische Links sind im Updatepaket verboten: {path}")
                total += info.file_size
                if total > MAX_EXTRACTED_BYTES:
                    raise UpdateError("Das entpackte Update wuerde groesser als 1 GiB.")
                if info.compress_size == 0 and info.file_size > 0:
                    raise UpdateError("Das Updatepaket besitzt ein unplausibles Kompressionsverhaeltnis.")
                if info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
                    raise UpdateError("Das Updatepaket besitzt ein unplausibles Kompressionsverhaeltnis.")
                target = destination.joinpath(*path.parts)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def _validate_application_payload(root: Path) -> None:
    required = [
        root / "pyproject.toml",
        root / "requirements.txt",
        root / "constraints-windows.txt",
        root / "transcriber_app" / "__init__.py",
        root / "transcriber_app" / "win_launcher.py",
    ]
    missing = [path.relative_to(root) for path in required if not path.is_file()]
    if missing:
        raise UpdateError("Updatepaket ist unvollstaendig: " + ", ".join(map(str, missing)))


def _run_checked(
    command: list[str],
    *,
    cwd: Path,
    progress: Callable[[str], None] | None,
    timeout: float = 30 * 60,
) -> None:
    if progress:
        progress("Komponenten werden installiert und geprueft...")
    result = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        details = (result.stdout + "\n" + result.stderr).strip()[-4000:]
        raise UpdateError(f"Vorbereitung der neuen Version fehlgeschlagen.\n{details}")


def _build_candidate_environment(root: Path, *, progress: Callable[[str], None] | None) -> None:
    _run_checked([sys.executable, "-m", "venv", str(root / ".venv")], cwd=root, progress=progress)
    python = root / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        python = root / ".venv" / "bin" / "python"
    _run_checked(
        [
            str(python), "-m", "pip", "install", "--upgrade", "--constraint",
            "constraints-windows.txt", "--only-binary=:all:", "pip", "setuptools", "wheel",
        ],
        cwd=root,
        progress=progress,
    )
    _run_checked(
        [str(python), "-m", "pip", "install", "--only-binary=:all:", "-r", "requirements.txt"],
        cwd=root,
        progress=progress,
    )
    if _gpu_runtime_is_installed():
        _run_checked(
            [
                str(python), "-m", "pip", "install", "--upgrade", "--only-binary=:all:",
                "--constraint", "constraints-windows.txt", *_GPU_RUNTIME_PACKAGES,
            ],
            cwd=root,
            progress=progress,
        )
    _run_checked([str(python), "-m", "transcriber_app", "--self-test"], cwd=root, progress=progress)
    _run_checked(
        [str(python), "-m", "transcriber_app.download_model"],
        cwd=root,
        progress=progress,
        timeout=4 * 60 * 60,
    )
    _run_checked(
        [str(python), "-m", "transcriber_app.smoke_checks"],
        cwd=root,
        progress=progress,
    )


def _gpu_runtime_is_installed() -> bool:
    for package in _GPU_RUNTIME_PACKAGES:
        try:
            importlib.metadata.distribution(package)
        except importlib.metadata.PackageNotFoundError:
            return False
    return True


def _verify_candidate_metadata(root: Path, manifest: UpdateManifest) -> None:
    init = (root / "transcriber_app" / "__init__.py").read_text(encoding="utf-8")
    expected = f'__version__ = "{manifest.version}"'
    if expected not in init:
        raise UpdateError("Paketversion und signiertes Manifest stimmen nicht ueberein.")
    config = (root / "transcriber_app" / "config.py").read_text(encoding="utf-8")
    if manifest.model.repo_id not in config or manifest.model.revision not in config:
        raise UpdateError("Modellfreigabe und Anwendungspaket stimmen nicht ueberein.")


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def launch_activation_helper(candidate: Path, manifest: UpdateManifest) -> None:
    command = [
        sys.executable,
        "-m",
        "transcriber_app.update_installer",
        "--candidate", str(candidate),
        "--version", str(manifest.version),
        "--sequence", str(manifest.release_sequence),
        "--artifact-sha256", manifest.artifact.sha256,
        "--wait-pid", str(os.getpid()),
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    subprocess.Popen(command, cwd=PROJECT_ROOT, creationflags=flags, close_fds=True)
