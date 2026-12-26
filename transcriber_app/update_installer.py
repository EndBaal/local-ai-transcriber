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
from contextlib import ExitStack, contextmanager, suppress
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


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    except OSError:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise


def _atomic_text(path: Path, text: str) -> None:
    _atomic_bytes(path, text.encode("utf-8"))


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


def _snapshot(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _restore_file(path: Path, original: bytes | None) -> None:
    if _snapshot(path) == original:
        return
    if original is None:
        path.unlink(missing_ok=True)
    else:
        _atomic_bytes(path, original)
    if _snapshot(path) != original:
        raise OSError(f"{path.name} weicht nach der Wiederherstellung vom Ausgangszustand ab.")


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


def _windows_child_handles(parent_pid: int, stack: ExitStack) -> list[int]:
    """Keep waitable handles to the venv launcher's children across taskkill."""
    import _winapi
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("usage", wintypes.DWORD),
            ("pid", wintypes.DWORD), ("heap", ctypes.c_size_t),
            ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
            ("parent", wintypes.DWORD), ("priority", wintypes.LONG),
            ("flags", wintypes.DWORD), ("exe", wintypes.WCHAR * 260),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    snapshot_processes = kernel.CreateToolhelp32Snapshot
    snapshot_processes.argtypes = (wintypes.DWORD, wintypes.DWORD)
    snapshot_processes.restype = wintypes.HANDLE
    first, following = kernel.Process32FirstW, kernel.Process32NextW
    for read_entry in (first, following):
        read_entry.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessEntry))
        read_entry.restype = wintypes.BOOL
    snapshot = snapshot_processes(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if snapshot == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    handles = []
    try:
        entry = ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        present = first(snapshot, ctypes.byref(entry))
        while present:
            if entry.parent == parent_pid:
                try:
                    handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, entry.pid)
                except OSError as exc:
                    if exc.winerror != 87:  # ERROR_INVALID_PARAMETER: process already exited.
                        raise
                else:
                    stack.callback(_winapi.CloseHandle, handle)
                    handles.append(handle)
            present = following(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        _winapi.CloseHandle(snapshot)
    return handles


def _stop_candidate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        import _winapi

        with ExitStack() as stack:
            children = _windows_child_handles(process.pid, stack)
            result = subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode and process.poll() is None:
                raise ActivationError("Der neue Anwendungsprozess konnte nicht beendet werden.")
            # taskkill can return before the actual GUI has released its files.
            for child in children:
                if _winapi.WaitForSingleObject(child, 10000) != _winapi.WAIT_OBJECT_0:
                    raise ActivationError("Der neue GUI-Prozess wurde nicht rechtzeitig beendet.")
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
    previous_pointer = _snapshot(CURRENT_VERSION_FILE)
    previous = previous_pointer.decode("utf-8").strip() if previous_pointer else None
    previous_state = _snapshot(UPDATE_STATE_FILE)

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
        recovery_errors = []
        if process is not None:
            try:
                _stop_candidate(process)
            except (OSError, subprocess.SubprocessError, ActivationError) as error:
                recovery_errors.append(f"Beenden der neuen Anwendung fehlgeschlagen: {error}")
        for path, original in ((CURRENT_VERSION_FILE, previous_pointer), (UPDATE_STATE_FILE, previous_state)):
            try:
                _restore_file(path, original)
            except OSError as error:
                recovery_errors.append(f"Wiederherstellung von {path.name} fehlgeschlagen: {error}")
        message = str(exc)
        if recovery_errors:
            message += " " + " ".join(recovery_errors) + " Automatischer Neustart gesperrt."
        failure = ActivationError(message)
        # Never route a reporting failure back through the pre-activation restart handler.
        try:
            _report_activation_failure(version, failure, restart=not recovery_errors)
        except OSError as error:
            raise ActivationError(f"{message} Fehlerbericht oder Neustart fehlgeschlagen: {error}") from error
        raise failure from exc
    finally:
        with suppress(OSError):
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
