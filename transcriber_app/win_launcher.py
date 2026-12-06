from __future__ import annotations

import contextlib
import ctypes
import json
import os
import sys
import tempfile
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable

from .config import APP_DATA_DIR
from . import __version__
from .updater import ACTIVATION_ID_ENV, UPDATE_HEALTH_FILE, UPDATE_RESULT_FILE, activation_health_file

APP_DATA_DIR_NAME = "LocalAITranscriber"
LOG_FILE_NAME = "app_start.log"
MAX_LOG_BYTES = 1_000_000
LOG_BACKUP_COUNT = 3


def _show_error(message: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(
            None,
            message,
            "Local AI Transcriber",
            0x00000010,
        )
    except Exception:
        pass


def _show_info(message: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(
            None,
            message,
            "Local AI Transcriber",
            0x00000040,
        )
    except Exception:
        pass


def _consume_update_result() -> None:
    try:
        raw = UPDATE_RESULT_FILE.read_text(encoding="utf-8")
        result = json.loads(raw)
        UPDATE_RESULT_FILE.unlink()
    except FileNotFoundError:
        return
    except (OSError, json.JSONDecodeError):
        return
    message = result.get("message") if isinstance(result, dict) else None
    if not isinstance(message, str):
        return
    if result.get("status") == "success":
        _show_info(message)
    else:
        _show_error(message)


def _mark_update_healthy() -> None:
    health_file = UPDATE_HEALTH_FILE  # Older activation helpers expect the shared marker.
    activation_id = os.environ.pop(ACTIVATION_ID_ENV, None)
    if activation_id is not None:
        try:
            health_file = activation_health_file(uuid.UUID(activation_id))
        except ValueError:
            return
    temporary = health_file.with_name(health_file.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps({"version": __version__, "pid": os.getpid(), "parent_pid": os.getppid()}) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, health_file)
    except OSError:
        temporary.unlink(missing_ok=True)


def _candidate_log_dirs() -> list[Path]:
    candidates = [
        APP_DATA_DIR / "logs",
        Path(tempfile.gettempdir()) / APP_DATA_DIR_NAME / "logs",
    ]
    return list(dict.fromkeys(candidates))


def _prepare_log_path() -> Path:
    errors: list[str] = []
    for log_dir in _candidate_log_dirs():
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / LOG_FILE_NAME
            if log_path.exists() and log_path.stat().st_size >= MAX_LOG_BYTES:
                _rotate_logs(log_path)
            # Creating the directory alone is insufficient: an existing log file
            # can still be read-only.  Probe the exact target before accepting it.
            with log_path.open("a", encoding="utf-8"):
                pass
            return log_path
        except OSError as exc:
            errors.append(f"{log_dir}: {exc}")
    raise OSError("Kein beschreibbares Logverzeichnis gefunden: " + "; ".join(errors))


def _rotate_logs(log_path: Path) -> None:
    oldest = log_path.with_name(f"{log_path.name}.{LOG_BACKUP_COUNT}")
    if oldest.exists():
        oldest.unlink()
    for index in range(LOG_BACKUP_COUNT - 1, 0, -1):
        source = log_path.with_name(f"{log_path.name}.{index}")
        if source.exists():
            source.replace(log_path.with_name(f"{log_path.name}.{index + 1}"))
    log_path.replace(log_path.with_name(f"{log_path.name}.1"))


def _run_gui(gui_main: Callable[[], object], log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8", newline="\n") as log_file:
        with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
            print(f"\n[{datetime.now().isoformat(timespec='seconds')}] App-Start")
            try:
                gui_main()
                return 0
            except Exception:
                traceback.print_exc()
                _show_error(
                    "Die App konnte nicht gestartet werden.\n\n"
                    f"Details wurden hier gespeichert:\n{log_path}"
                )
                return 1


def main() -> int:
    log_path: Path | None = None
    try:
        log_path = _prepare_log_path()
        _consume_update_result()

        def load_and_run_gui() -> None:
            from .gui import main as gui_main

            gui_main(on_started=_mark_update_healthy)

        return _run_gui(load_and_run_gui, log_path)
    except Exception:
        trace = traceback.format_exc()
        try:
            print(trace, file=sys.__stderr__, end="")
        except Exception:
            pass
        location = f"\n\nLogdatei: {log_path}" if log_path else ""
        _show_error(
            "Die App konnte nicht initialisiert werden.\n"
            "Bitte starten Sie Start_Transcriber.bat fuer weitere Hinweise."
            f"{location}"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
