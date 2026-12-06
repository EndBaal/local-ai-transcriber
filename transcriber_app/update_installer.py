from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from packaging.version import InvalidVersion, Version

from . import __version__
from .file_lock import LockBusyError, exclusive_file_lock
from .config import APP_DATA_DIR, INSTALL_ROOT
from .updater import (
    ACTIVATION_ID_ENV,
    CURRENT_VERSION_FILE,
    UPDATE_RESULT_FILE,
    UPDATE_STATE_FILE,
    VERSIONS_DIR,
    UPDATE_DIR,
    UpdateError,
    _exclusive_update_lock,
    _read_installed_sequence,
    activation_health_file,
)


class ActivationError(RuntimeError):
    pass


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _atomic_json(path: Path, data: object) -> None:
    _atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


@contextmanager
def _activation_lock() -> Iterator[None]:
    lock_path = APP_DATA_DIR / "update-activation.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with exclusive_file_lock(lock_path):
            yield
    except LockBusyError as exc:
        raise ActivationError("Eine andere Updateinstallation laeuft bereits.") from exc


def _wait_for_process(pid: int, timeout: float = 120.0) -> None:
    if pid <= 0 or pid == os.getpid():
        raise ActivationError("Ungueltige Prozess-ID fuer die Updateaktivierung.")
    if os.name == "nt":
        synchronize = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return
        try:
            result = ctypes.windll.kernel32.WaitForSingleObject(handle, int(timeout * 1000))
            if result == 0x00000102:
                raise ActivationError("Die Anwendung wurde nicht rechtzeitig beendet.")
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.1)
    raise ActivationError("Die Anwendung wurde nicht rechtzeitig beendet.")


def _validate_candidate(candidate: Path, version: str, sequence: int, artifact_sha256: str) -> None:
    versions_root = VERSIONS_DIR.resolve()
    resolved = candidate.resolve()
    if resolved.parent != versions_root or resolved.name != version:
        raise ActivationError("Das vorbereitete Update liegt ausserhalb des Versionsordners.")
    marker_path = resolved / ".prepared-update.json"
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ActivationError("Der Vorbereitungsnachweis des Updates fehlt.") from exc
    if (
        marker.get("version") != version
        or marker.get("release_sequence") != sequence
        or marker.get("artifact_sha256") != artifact_sha256
    ):
        raise ActivationError("Der Vorbereitungsnachweis passt nicht zum Update.")
    python = resolved / ".venv" / "Scripts" / "pythonw.exe"
    if os.name == "nt" and not python.is_file():
        raise ActivationError("Die vorbereitete Python-Umgebung ist unvollstaendig.")


def _restore_previous(previous: str | None, previous_state: bytes | None) -> None:
    if previous:
        _atomic_text(CURRENT_VERSION_FILE, previous + "\n")
    else:
        CURRENT_VERSION_FILE.unlink(missing_ok=True)
    if previous_state is not None:
        temporary_state = UPDATE_STATE_FILE.with_name(
            UPDATE_STATE_FILE.name + f".{uuid.uuid4().hex}.tmp"
        )
        temporary_state.parent.mkdir(parents=True, exist_ok=True)
        temporary_state.write_bytes(previous_state)
        os.replace(temporary_state, UPDATE_STATE_FILE)
    else:
        UPDATE_STATE_FILE.unlink(missing_ok=True)


def _start_candidate(candidate: Path, activation_id: uuid.UUID) -> subprocess.Popen:
    if os.name == "nt":
        python = candidate / ".venv" / "Scripts" / "pythonw.exe"
    else:
        python = candidate / ".venv" / "bin" / "python"
    environment = os.environ.copy()
    environment["TRANSCRIBER_INSTALL_ROOT"] = str(INSTALL_ROOT)
    environment[ACTIVATION_ID_ENV] = str(activation_id)
    return subprocess.Popen(
        [str(python), "-m", "transcriber_app.win_launcher"],
        cwd=candidate,
        env=environment,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        close_fds=True,
    )


def _wait_for_health(
    process: subprocess.Popen, version: str, health_file: Path, timeout: float = 60.0
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            health = json.loads(health_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            health = None
        if process.poll() is not None:
            return False
        if isinstance(health, dict) and health.get("version") == version:
            # Windows venvs can launch the real Python interpreter as a child.
            if health.get("pid") == process.pid or (
                os.name == "nt" and health.get("parent_pid") == process.pid
            ):
                return True
        time.sleep(0.2)
    return False


def _show_success(version: str) -> None:
    message = f"Das Update auf Version {version} wurde erfolgreich abgeschlossen."
    try:
        ctypes.windll.user32.MessageBoxW(None, message, "Local AI Transcriber", 0x00000040)
    except Exception:
        print(message)


def _stop_candidate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        # pythonw.exe in a Windows venv can own a child running the actual GUI.
        result = subprocess.run(
            ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode and process.poll() is None:
            raise ActivationError("Der neue Anwendungsprozess konnte nicht beendet werden.")
    else:
        process.terminate()
    process.wait(timeout=10)


def _prune_old_versions(current: str, previous: str | None) -> None:
    keep = {current}
    if previous:
        keep.add(previous)
    try:
        children = list(VERSIONS_DIR.iterdir())
    except OSError:
        return
    installed = Version(current)
    for child in children:
        try:
            older = Version(child.name) < installed
        except InvalidVersion:
            continue
        if older and child.name not in keep and child.is_dir():
            shutil.rmtree(child, ignore_errors=True)


def activate(
    candidate: Path,
    version: str,
    sequence: int,
    artifact_sha256: str,
    wait_pid: int,
) -> None:
    _wait_for_process(wait_pid)
    with _activation_lock():
        try:
            # Preparation can replace a version directory. Exclude it until the
            # pointer and installed sequence have both been committed.
            with _exclusive_update_lock(APP_DATA_DIR / UPDATE_DIR.name):
                _activate_locked(candidate, version, sequence, artifact_sha256)
        except (UpdateError, OSError, ValueError) as exc:
            _report_activation_failure(version, exc)
            raise ActivationError(str(exc)) from exc
    _show_success(version)


def _activate_locked(candidate: Path, version: str, sequence: int, artifact_sha256: str) -> None:
    try:
        previous = CURRENT_VERSION_FILE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        previous = None
    try:
        previous_state = UPDATE_STATE_FILE.read_bytes()
    except FileNotFoundError:
        previous_state = None

    # Both reads happen under the same lock as preparation and activation.
    installed_sequence = _read_installed_sequence(UPDATE_STATE_FILE)
    if Version(version) <= Version(previous or __version__) or sequence <= installed_sequence:
        raise ActivationError("Das vorbereitete Update wurde zwischenzeitlich ueberholt.")

    activation_id = uuid.uuid4()
    health_file = activation_health_file(activation_id)
    process = None
    try:
        _validate_candidate(candidate, version, sequence, artifact_sha256)
        _atomic_text(CURRENT_VERSION_FILE, version + "\n")
        process = _start_candidate(candidate, activation_id)
        if not _wait_for_health(process, version, health_file):
            raise ActivationError("Die neue Version hat den Starttest nicht bestaetigt.")
        _atomic_json(
            UPDATE_STATE_FILE,
            {
                "version": version,
                "release_sequence": sequence,
                "installed_at": datetime.now(timezone.utc).isoformat(),
            },
        )
    except Exception as exc:
        stop_error = None
        if process is not None:
            try:
                _stop_candidate(process)
            except (OSError, subprocess.SubprocessError, ActivationError) as error:
                stop_error = error
        _restore_previous(previous, previous_state)
        if stop_error is not None:
            message = ActivationError(f"{exc} Die neue Anwendung bitte vor dem Neustart schliessen: {stop_error}")
            _report_activation_failure(version, message, restart=False)
            raise message from stop_error
        _report_activation_failure(version, exc)
        raise ActivationError(str(exc)) from exc
    finally:
        health_file.unlink(missing_ok=True)
    _prune_old_versions(version, previous)


def _report_activation_failure(version: str, exc: Exception, *, restart: bool = True) -> None:
    _atomic_json(
        UPDATE_RESULT_FILE,
        {
            "status": "error",
            "version": version,
            "message": f"Das Update konnte nicht aktiviert werden: {exc}",
        },
    )
    if restart:
        _restart_application()


def _restart_application() -> None:
    launcher = INSTALL_ROOT / "Start_Transcriber.vbs"
    if os.name == "nt" and launcher.is_file():
        subprocess.Popen(
            ["wscript.exe", str(launcher)],
            cwd=INSTALL_ROOT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            close_fds=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Activate a prepared application update.")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--sequence", required=True, type=int)
    parser.add_argument("--artifact-sha256", required=True)
    parser.add_argument("--wait-pid", required=True, type=int)
    args = parser.parse_args()
    try:
        activate(
            Path(args.candidate),
            args.version,
            args.sequence,
            args.artifact_sha256,
            args.wait_pid,
        )
        return 0
    except Exception as exc:
        print(f"Updateaktivierung fehlgeschlagen: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
