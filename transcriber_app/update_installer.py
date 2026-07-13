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
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .config import APP_DATA_DIR, INSTALL_ROOT
from .updater import (
    CURRENT_VERSION_FILE,
    UPDATE_HEALTH_FILE,
    UPDATE_RESULT_FILE,
    UPDATE_STATE_FILE,
    VERSIONS_DIR,
    _process_is_running,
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
def _activation_lock():
    lock_path = APP_DATA_DIR / "update-activation.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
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
                lock_path.unlink(missing_ok=True)
                continue
            raise ActivationError("Eine andere Updateinstallation laeuft bereits.") from exc
    if descriptor is None:
        raise ActivationError("Die Updateinstallation konnte nicht gesperrt werden.")
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        yield
    finally:
        os.close(descriptor)
        lock_path.unlink(missing_ok=True)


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


def _start_candidate(candidate: Path) -> subprocess.Popen:
    if os.name == "nt":
        python = candidate / ".venv" / "Scripts" / "pythonw.exe"
    else:
        python = candidate / ".venv" / "bin" / "python"
    environment = os.environ.copy()
    environment["TRANSCRIBER_INSTALL_ROOT"] = str(INSTALL_ROOT)
    return subprocess.Popen(
        [str(python), "-m", "transcriber_app.win_launcher"],
        cwd=candidate,
        env=environment,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        close_fds=True,
    )


def _wait_for_health(process: subprocess.Popen, version: str, timeout: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            health = json.loads(UPDATE_HEALTH_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            health = None
        if isinstance(health, dict) and health.get("version") == version:
            return True
        if process.poll() is not None:
            return False
        time.sleep(0.2)
    return False


def _show_success(version: str) -> None:
    message = f"Das Update auf Version {version} wurde erfolgreich abgeschlossen."
    try:
        ctypes.windll.user32.MessageBoxW(None, message, "Local AI Transcriber", 0x00000040)
    except Exception:
        print(message)


def _prune_old_versions(current: str, previous: str | None) -> None:
    keep = {current}
    if previous:
        keep.add(previous)
    try:
        children = list(VERSIONS_DIR.iterdir())
    except OSError:
        return
    for child in children:
        if child.is_dir() and child.name not in keep:
            shutil.rmtree(child, ignore_errors=True)


def activate(
    candidate: Path,
    version: str,
    sequence: int,
    artifact_sha256: str,
    wait_pid: int,
) -> None:
    previous = None
    previous_state: bytes | None = None
    if CURRENT_VERSION_FILE.is_file():
        previous = CURRENT_VERSION_FILE.read_text(encoding="utf-8").strip()
    try:
        previous_state = UPDATE_STATE_FILE.read_bytes()
    except FileNotFoundError:
        pass
    _wait_for_process(wait_pid)
    with _activation_lock():
        try:
            _validate_candidate(candidate, version, sequence, artifact_sha256)
            UPDATE_HEALTH_FILE.unlink(missing_ok=True)
            _atomic_text(CURRENT_VERSION_FILE, version + "\n")
            process = _start_candidate(candidate)
            if not _wait_for_health(process, version):
                if process.poll() is None:
                    process.terminate()
                raise ActivationError("Die neue Version hat den Starttest nicht bestaetigt.")
            _atomic_json(
                UPDATE_STATE_FILE,
                {
                    "version": version,
                    "release_sequence": sequence,
                    "installed_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            _prune_old_versions(version, previous)
            _show_success(version)
        except Exception as exc:
            _restore_previous(previous, previous_state)
            _atomic_json(
                UPDATE_RESULT_FILE,
                {
                    "status": "error",
                    "version": version,
                    "message": f"Das Update konnte nicht aktiviert werden: {exc}",
                },
            )
            _restart_application()
            raise
        finally:
            UPDATE_HEALTH_FILE.unlink(missing_ok=True)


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
