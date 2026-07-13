from __future__ import annotations

import gc
import os
import shutil
import uuid
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Callable

from .config import (
    DEFAULT_CHUNK_SECONDS,
    DEFAULT_MODEL_DIR,
    DEFAULT_QUALITY_PROFILE_ID,
    MAX_CHUNK_SECONDS,
    MIN_CHUNK_SECONDS,
    get_quality_profile,
)
from .errors import TranscriberUserError, TranscriptionCancelled
from .ffmpeg_tools import AudioChunk, CancellationEvent, iter_audio_chunks
from .formatting import build_unique_output_path, format_timestamp
from .model_manager import is_cuda_runtime_error, load_asr_model, require_local_model


ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class TranscriptionOptions:
    quality_profile: str = DEFAULT_QUALITY_PROFILE_ID
    language_code: str | None = None
    output_dir: Path | None = None
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS
    prefer_gpu: bool = True


@dataclass(frozen=True)
class TranscriptionResult:
    output_path: Path
    device: str
    compute_type: str
    output_format: str
    segments_written: int


class _TranscriptTransaction:
    """Reserve a unique destination and either commit or remove every artifact."""

    def __init__(self, media_path: Path, output_dir: Path) -> None:
        self.media_path = media_path
        self.output_dir = output_dir
        self.output_path: Path | None = None
        self.partial_path: Path | None = None
        self._committed = False

    def reserve(self) -> Path:
        while True:
            candidate = build_unique_output_path(self.media_path, self.output_dir)
            try:
                # The placeholder atomically claims this name. Existing transcripts
                # are never opened for writing.
                with open(candidate, "xb"):
                    pass
            except FileExistsError:
                continue
            self.output_path = candidate
            self.partial_path = self.output_dir / (
                f".{candidate.name}.{uuid.uuid4().hex}.partial"
            )
            return candidate

    def open_partial(self):
        if self.partial_path is None:
            raise RuntimeError("Ausgabe wurde noch nicht reserviert.")
        return open(self.partial_path, "x", encoding="utf-8", newline="\n")

    def commit(self) -> Path:
        if self.output_path is None or self.partial_path is None:
            raise RuntimeError("Ausgabe wurde noch nicht reserviert.")
        os.replace(self.partial_path, self.output_path)
        self._committed = True
        return self.output_path

    def rollback(self) -> list[str]:
        failures: list[str] = []
        if self.partial_path is not None:
            try:
                self.partial_path.unlink(missing_ok=True)
            except OSError as exc:
                failures.append(f"{self.partial_path}: {exc}")
        if not self._committed and self.output_path is not None:
            try:
                self.output_path.unlink(missing_ok=True)
            except OSError as exc:
                failures.append(f"{self.output_path}: {exc}")
        return failures


def validate_input_media(media_path: Path) -> None:
    if not media_path:
        raise TranscriberUserError("Bitte waehlen Sie zuerst eine Audio- oder Videodatei aus.")
    media_path = Path(media_path)
    if not media_path.exists():
        raise TranscriberUserError("Die ausgewaehlte Datei existiert nicht mehr.")
    if not media_path.is_file():
        raise TranscriberUserError("Der ausgewaehlte Pfad ist keine Datei.")
validate_input_video = validate_input_media


def _check_output_dir(output_dir: Path) -> None:
    if not output_dir.exists():
        raise TranscriberUserError("Der Ausgabeordner existiert nicht.")
    if not output_dir.is_dir():
        raise TranscriberUserError("Der Ausgabeort ist kein Ordner.")
    if not os.access(output_dir, os.W_OK):
        raise TranscriberUserError("Der Ausgabeordner ist nicht beschreibbar.")


def _validate_options(options: TranscriptionOptions) -> dict[str, object]:
    if not isinstance(options, TranscriptionOptions):
        raise TranscriberUserError("Die Transkriptionsoptionen sind ungueltig.")
    if (
        isinstance(options.chunk_seconds, bool)
        or not isinstance(options.chunk_seconds, int)
        or not MIN_CHUNK_SECONDS <= options.chunk_seconds <= MAX_CHUNK_SECONDS
    ):
        raise TranscriberUserError(
            "Die Laenge der Audiostuecke muss zwischen einer Sekunde und sechs Stunden liegen."
        )
    if options.language_code is not None and (
        not isinstance(options.language_code, str) or not options.language_code.strip()
    ):
        raise TranscriberUserError("Die gewaehlte Sprache ist ungueltig.")
    if not isinstance(options.prefer_gpu, bool):
        raise TranscriberUserError("Die GPU-Einstellung ist ungueltig.")
    return _profile_settings(options.quality_profile)


def _profile_settings(profile_name: str) -> dict[str, object]:
    profile = get_quality_profile(profile_name)
    if profile is None:
        raise TranscriberUserError("Die gewaehlte Qualitaetsstufe ist unbekannt.")
    return profile.as_transcribe_kwargs()


def _transcribe_chunk_to_rows(
    loaded_model: object,
    chunk: AudioChunk,
    *,
    profile: dict[str, object],
    language_code: str | None,
    cancel_event: CancellationEvent | None = None,
) -> tuple[list[str], object]:
    _raise_if_cancelled(cancel_event)
    segments, info = loaded_model.transcribe(
        str(chunk.path),
        language=language_code,
        task="transcribe",
        beam_size=profile["beam_size"],
        best_of=profile["best_of"],
        temperature=profile["temperature"],
        condition_on_previous_text=profile["condition_on_previous_text"],
        vad_filter=profile["vad_filter"],
        word_timestamps=False,
    )

    rows: list[str] = []
    for segment in segments:
        _raise_if_cancelled(cancel_event)
        text = (segment.text or "").strip()
        if not text:
            continue
        start = chunk.offset_seconds + float(segment.start)
        end = chunk.offset_seconds + float(segment.end)
        rows.append(f"[{format_timestamp(start)} - {format_timestamp(end)}] {text}\n")
    return rows, info


def _raise_transcription_error(exc: BaseException, *, device: str) -> None:
    details = str(exc)
    if isinstance(exc, MemoryError):
        where = "GPU- oder Arbeitsspeicher" if device == "cuda" else "Arbeitsspeicher"
        raise TranscriberUserError(
            f"Nicht genug {where} fuer diese Transkription.", details=details or None
        ) from exc
    if isinstance(exc, RuntimeError) and "out of memory" in details.lower():
        raise TranscriberUserError(
            "Nicht genug GPU- oder Arbeitsspeicher fuer diese Transkription.",
            details=details,
        ) from exc
    if isinstance(exc, OSError):
        raise TranscriberUserError(
            "Ein Audiostueck konnte vom Transkriptionsmodell nicht gelesen werden.",
            details=details,
        ) from exc
    if isinstance(exc, RuntimeError):
        raise TranscriberUserError(
            "Das Transkriptionsmodell konnte ein Audiostueck nicht verarbeiten.",
            details=details,
        ) from exc
    raise exc


def _transcribe_with_cpu_fallback(
    loaded: object,
    chunk: AudioChunk,
    *,
    profile: dict[str, object],
    language_code: str | None,
    progress: ProgressCallback,
    cancel_event: CancellationEvent | None = None,
) -> tuple[list[str], object, object, bool]:
    try:
        rows, info = _transcribe_chunk_to_rows(
            loaded.model,
            chunk,
            profile=profile,
            language_code=language_code,
            cancel_event=cancel_event,
        )
        return rows, info, loaded, False
    except (RuntimeError, OSError) as exc:
        if loaded.device != "cuda" or not is_cuda_runtime_error(exc):
            _raise_transcription_error(exc, device=loaded.device)

        progress(
            "GPU-Laufzeitfehler erkannt. Die App wechselt auf CPU-Fallback "
            "und versucht dieses Audiostueck erneut."
        )
        progress(f"GPU-Details: {exc}")
        # Drop the heavyweight model even though the small LoadedAsrModel wrapper
        # is still referenced by the caller until this helper returns.
        gpu_model = loaded.model
        loaded.model = None
        del gpu_model
        gc.collect()
        _raise_if_cancelled(cancel_event)
        cpu_loaded = load_asr_model(
            model_dir=DEFAULT_MODEL_DIR,
            progress=progress,
            prefer_gpu=False,
        )
        _raise_if_cancelled(cancel_event)
        try:
            rows, info = _transcribe_chunk_to_rows(
                cpu_loaded.model,
                chunk,
                profile=profile,
                language_code=language_code,
                cancel_event=cancel_event,
            )
            return rows, info, cpu_loaded, True
        except (MemoryError, RuntimeError, OSError) as cpu_exc:
            _raise_transcription_error(cpu_exc, device=cpu_loaded.device)
    except MemoryError as exc:
        _raise_transcription_error(exc, device=loaded.device)

    raise AssertionError("Unerreichbarer Transkriptionspfad")


def _remove_owned_chunk(chunk: AudioChunk, work_dir: Path) -> None:
    try:
        chunk_path = Path(chunk.path).resolve()
        if chunk_path.is_relative_to(work_dir.resolve()):
            chunk_path.unlink(missing_ok=True)
    except OSError:
        # The whole private work directory is removed in the outer finally block.
        pass


def _cleanup_work_dir(work_dir: Path, progress: ProgressCallback) -> None:
    try:
        shutil.rmtree(work_dir)
    except FileNotFoundError:
        pass
    except OSError as exc:
        progress(f"Warnung: Temporaere Audiodateien konnten nicht vollstaendig entfernt werden: {exc}")


def transcribe_media(
    media_path: Path,
    options: TranscriptionOptions,
    *,
    progress: ProgressCallback,
    cancel_event: CancellationEvent | None = None,
) -> TranscriptionResult:
    media_path = Path(media_path)
    validate_input_media(media_path)
    if not callable(progress):
        raise TranscriberUserError("Die Fortschrittsmeldung ist ungueltig.")
    profile = _validate_options(options)

    try:
        output_dir = Path(options.output_dir) if options.output_dir else media_path.parent
    except (TypeError, ValueError) as exc:
        raise TranscriberUserError("Der Ausgabeordner ist ungueltig.", details=str(exc)) from exc
    _check_output_dir(output_dir)
    require_local_model(DEFAULT_MODEL_DIR)

    progress("Sprecherabschnitte sind offline ohne API-Key nicht zuverlaessig aktiviert.")
    progress("Ausgabeformat: Zeitstempel plus Text ohne Sprecher.")

    transaction = _TranscriptTransaction(media_path, output_dir)
    work_dir = output_dir / f".local_ai_transcriber_{uuid.uuid4().hex}"
    segments_written = 0

    try:
        transaction.reserve()
        work_dir.mkdir(parents=False, exist_ok=False)
        chunk_iterator = iter(
            iter_audio_chunks(
                media_path,
                work_dir,
                chunk_seconds=options.chunk_seconds,
                progress=progress,
                cancel_event=cancel_event,
            )
        )
        try:
            first_chunk = next(chunk_iterator)
        except StopIteration as exc:
            raise TranscriberUserError(
                "Audio konnte nicht extrahiert werden. Es wurde kein Audiostueck erzeugt."
            ) from exc

        _raise_if_cancelled(cancel_event)
        loaded = load_asr_model(
            model_dir=DEFAULT_MODEL_DIR,
            progress=progress,
            prefer_gpu=options.prefer_gpu,
        )
        _raise_if_cancelled(cancel_event)
        device_history = [loaded.device]
        progress("Transkription startet. Lange Dateien werden Stueck fuer Stueck verarbeitet.")

        with transaction.open_partial() as output_file:
            for index, chunk in enumerate(chain([first_chunk], chunk_iterator), start=1):
                try:
                    _raise_if_cancelled(cancel_event)
                    progress(f"Transkribiere Audiostueck {index}.")
                    rows, info, loaded, used_fallback = _transcribe_with_cpu_fallback(
                        loaded,
                        chunk,
                        profile=profile,
                        language_code=options.language_code,
                        progress=progress,
                        cancel_event=cancel_event,
                    )
                    if used_fallback:
                        device_history.append(loaded.device)

                    if index == 1 and getattr(info, "language", None):
                        probability = getattr(info, "language_probability", None)
                        if probability is not None:
                            progress(
                                f"Erkannte Sprache: {info.language} ({probability:.0%} Sicherheit)."
                            )
                        else:
                            progress(f"Erkannte Sprache: {info.language}.")

                    output_file.writelines(rows)
                    output_file.flush()
                    segments_written += len(rows)
                    _raise_if_cancelled(cancel_event)
                finally:
                    _remove_owned_chunk(chunk, work_dir)

        output_path = transaction.commit()
        progress(f"Transkript gespeichert: {output_path}")
        return TranscriptionResult(
            output_path=output_path,
            device=" -> ".join(dict.fromkeys(device_history)),
            compute_type=loaded.compute_type,
            output_format="Zeitstempel ohne Sprecher",
            segments_written=segments_written,
        )
    except TranscriberUserError:
        raise
    except FileExistsError as exc:
        raise TranscriberUserError(
            "Die Ausgabedatei konnte nicht exklusiv angelegt werden. Bitte starten Sie erneut.",
            details=str(exc),
        ) from exc
    except PermissionError as exc:
        raise TranscriberUserError(
            "Die Ausgabedatei konnte nicht geschrieben werden. Bitte pruefen Sie den Ausgabeordner.",
            details=str(exc),
        ) from exc
    except OSError as exc:
        raise TranscriberUserError(
            "Die Transkriptionsdateien konnten nicht sicher verarbeitet werden.",
            details=str(exc),
        ) from exc
    except Exception as exc:
        raise TranscriberUserError(
            "Die Transkription wurde wegen eines unerwarteten Laufzeitfehlers abgebrochen.",
            details=str(exc),
        ) from exc
    finally:
        rollback_failures = transaction.rollback()
        if rollback_failures:
            progress(
                "Warnung: Temporaere Transkriptionsdateien konnten nicht vollstaendig "
                f"entfernt werden: {'; '.join(rollback_failures)}"
            )
        _cleanup_work_dir(work_dir, progress)


def _raise_if_cancelled(cancel_event: CancellationEvent | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise TranscriptionCancelled("Die Transkription wurde abgebrochen.")


transcribe_video = transcribe_media
