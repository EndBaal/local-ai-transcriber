from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Protocol

from .config import MAX_CHUNK_SECONDS, MIN_CHUNK_SECONDS
from .errors import TranscriberUserError, TranscriptionCancelled


ProgressCallback = Callable[[str], None]
_MAX_FFMPEG_LOG_BYTES = 16 * 1024
_PROCESS_POLL_SECONDS = 0.1


class CancellationEvent(Protocol):
    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class AudioChunk:
    path: Path
    offset_seconds: float
    duration_seconds: float


def _cancelled(cancel_event: CancellationEvent | None) -> bool:
    return bool(cancel_event is not None and cancel_event.is_set())


def _raise_if_cancelled(cancel_event: CancellationEvent | None) -> None:
    if _cancelled(cancel_event):
        raise TranscriptionCancelled("Die Transkription wurde abgebrochen.")


def get_ffmpeg_exe() -> str:
    env_binary = os.environ.get("FFMPEG_BINARY")
    if env_binary and Path(env_binary).is_file():
        return env_binary

    system_binary = shutil.which("ffmpeg")
    if system_binary:
        return system_binary

    try:
        import imageio_ffmpeg

        packaged_binary = imageio_ffmpeg.get_ffmpeg_exe()
        if packaged_binary and Path(packaged_binary).is_file():
            return packaged_binary
    except Exception as exc:  # pragma: no cover - depends on local install
        raise TranscriberUserError(
            "FFmpeg wurde nicht gefunden. Bitte fuehren Sie zuerst setup_windows.ps1 aus.",
            details=(
                "Die Anwendung braucht FFmpeg, um Audio lokal aus Videos zu extrahieren. "
                "Das Setup installiert normalerweise das Python-Paket imageio-ffmpeg, "
                "das einen lokalen FFmpeg-Binaerpfad bereitstellt."
            ),
        ) from exc

    raise TranscriberUserError(
        "FFmpeg wurde nicht gefunden. Bitte fuehren Sie zuerst setup_windows.ps1 aus."
    )


def check_ffmpeg_available() -> tuple[bool, str]:
    try:
        exe = get_ffmpeg_exe()
        result = subprocess.run(
            [exe, "-version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if result.returncode == 0:
            first_line = (result.stdout or "").splitlines()[0] if result.stdout else exe
            return True, first_line
        return False, (result.stderr or "")[-_MAX_FFMPEG_LOG_BYTES:].strip() or (
            "FFmpeg antwortet nicht korrekt."
        )
    except Exception as exc:
        return False, str(exc)


def _wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav_file:
        frames = wav_file.getnframes()
        rate = wav_file.getframerate()
        if rate <= 0:
            return 0.0
        return frames / float(rate)


def _read_log_tail(log_file: object, limit: int = _MAX_FFMPEG_LOG_BYTES) -> str:
    log_file.seek(0, os.SEEK_END)
    size = log_file.tell()
    log_file.seek(max(0, size - limit), os.SEEK_SET)
    return log_file.read().decode("utf-8", errors="replace").strip()


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
    except OSError:
        # The process may have exited between poll() and terminate().
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            return
        process.wait(timeout=3)


def _run_ffmpeg(
    command: list[str],
    *,
    cancel_event: CancellationEvent | None = None,
) -> tuple[int, str]:
    """Run FFmpeg without retaining unbounded process output in memory."""
    _raise_if_cancelled(cancel_event)
    with tempfile.TemporaryFile(mode="w+b") as log_file:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=log_file,
            )
        except FileNotFoundError as exc:
            raise TranscriberUserError(
                "FFmpeg konnte nicht gestartet werden. Bitte fuehren Sie das Setup erneut aus."
            ) from exc
        except OSError as exc:
            raise TranscriberUserError(
                "Audio konnte nicht extrahiert werden, weil FFmpeg nicht gestartet werden konnte.",
                details=str(exc),
            ) from exc

        try:
            while process.poll() is None:
                if _cancelled(cancel_event):
                    raise TranscriptionCancelled("Die Transkription wurde abgebrochen.")
                time.sleep(_PROCESS_POLL_SECONDS)
            return process.returncode, _read_log_tail(log_file)
        except BaseException:
            _stop_process(process)
            raise


def _audio_extraction_error(details: str) -> TranscriberUserError:
    user_hint = "Die Datei konnte nicht gelesen werden oder enthaelt keine unterstuetzte Audiospur."
    lowered = details.lower()
    if "invalid data found" in lowered:
        user_hint = "Die Datei wirkt beschaedigt oder ist keine lesbare Audio-/Videodatei."
    elif "matches no streams" in lowered or "does not contain any stream" in lowered:
        user_hint = "In der Datei wurde keine Audiospur gefunden."
    return TranscriberUserError(
        f"Audio konnte nicht aus der Datei extrahiert werden. {user_hint}",
        details=details or None,
    )


def _chunk_command(
    ffmpeg_exe: str,
    media_path: Path,
    chunk_path: Path,
    *,
    offset_seconds: float,
    chunk_seconds: int,
) -> list[str]:
    return [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-ss",
        str(offset_seconds),
        "-i",
        str(media_path),
        "-map",
        "0:a:0",
        "-vn",
        "-t",
        str(chunk_seconds),
        # Input seeking rebases timestamps to this window. Preserve that clock
        # in timestamp-less PCM by padding late starts and packet gaps.
        "-af",
        "aresample=16000:async=1:first_pts=0:min_hard_comp=0.001",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(chunk_path),
    ]


def iter_audio_chunks(
    media_path: Path,
    work_dir: Path,
    *,
    chunk_seconds: int,
    progress: ProgressCallback,
    cancel_event: CancellationEvent | None = None,
) -> Iterable[AudioChunk]:
    """Extract and yield one bounded PCM chunk at a time.

    The caller can process and delete each yielded file before requesting the next
    item, so long recordings do not have to be materialized completely on disk.
    """
    if (
        isinstance(chunk_seconds, bool)
        or not isinstance(chunk_seconds, int)
        or not MIN_CHUNK_SECONDS <= chunk_seconds <= MAX_CHUNK_SECONDS
    ):
        raise TranscriberUserError(
            "Die Laenge der Audiostuecke muss zwischen einer Sekunde und sechs Stunden liegen."
        )

    media_path = Path(media_path)
    work_dir = Path(work_dir)
    chunks_dir = work_dir / "audio_chunks"
    try:
        chunks_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise TranscriberUserError(
            "Der temporaere Audioordner konnte nicht erstellt werden.", details=str(exc)
        ) from exc

    ffmpeg_exe = get_ffmpeg_exe()
    progress("Audio wird lokal aus der Datei gelesen und stueckweise verarbeitet.")

    index = 0
    while True:
        _raise_if_cancelled(cancel_event)
        # Input seeking follows the requested media timeline, never the rounded
        # duration of resampled WAV output. This avoids cumulative drift.
        offset = float(index * chunk_seconds)
        chunk_path = chunks_dir / f"chunk_{index:05d}.wav"
        command = _chunk_command(
            ffmpeg_exe,
            media_path,
            chunk_path,
            offset_seconds=offset,
            chunk_seconds=chunk_seconds,
        )
        returncode, details = _run_ffmpeg(command, cancel_event=cancel_event)
        if returncode != 0:
            chunk_path.unlink(missing_ok=True)
            raise _audio_extraction_error(details)
        if not chunk_path.is_file():
            if index == 0:
                raise TranscriberUserError(
                    "Audio konnte nicht extrahiert werden. Es wurde keine Audiodatei erzeugt."
                )
            break

        try:
            duration = _wav_duration_seconds(chunk_path)
        except (wave.Error, OSError, EOFError) as exc:
            chunk_path.unlink(missing_ok=True)
            raise TranscriberUserError(
                "Ein extrahiertes Audiostueck konnte nicht gelesen werden.",
                details=str(exc),
            ) from exc

        if duration <= 0:
            chunk_path.unlink(missing_ok=True)
            if index == 0:
                raise TranscriberUserError(
                    "Audio konnte nicht extrahiert werden. Die Audiospur ist leer."
                )
            break

        yield AudioChunk(
            path=chunk_path,
            offset_seconds=offset,
            duration_seconds=duration,
        )
        index += 1

    progress(f"Audioverarbeitung abgeschlossen: {index} Audiostueck(e).")


def extract_audio_chunks(
    video_path: Path,
    work_dir: Path,
    *,
    chunk_seconds: int,
    progress: ProgressCallback,
    cancel_event: CancellationEvent | None = None,
) -> list[AudioChunk]:
    """Backward-compatible eager wrapper around :func:`iter_audio_chunks`."""
    return list(
        iter_audio_chunks(
            video_path,
            work_dir,
            chunk_seconds=chunk_seconds,
            progress=progress,
            cancel_event=cancel_event,
        )
    )
