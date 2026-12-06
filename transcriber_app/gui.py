from __future__ import annotations

import inspect
import queue
import sys
import threading
import time
import tkinter as tk
import traceback
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from .config import (
    DEFAULT_QUALITY_PROFILE_ID,
    LANGUAGE_CHOICES,
    QUALITY_PROFILE_LABELS,
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_MEDIA_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
)
from .errors import TranscriberUserError, TranscriptionCancelled
from .gpu import detect_gpu_status
from .pipeline import TranscriptionOptions, transcribe_media
from .release_source import NoStableReleaseError
from .updater import UpdateCandidate, UpdateError, UpdateService, launch_activation_helper


class UiEventKind(str, Enum):
    LOG = "log"
    GPU_STATUS = "gpu_status"
    GPU_ERROR = "gpu_error"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"
    UPDATE_CHECKING = "update_checking"
    UPDATE_AVAILABLE = "update_available"
    UPDATE_CURRENT = "update_current"
    UPDATE_NO_RELEASE = "update_no_release"
    UPDATE_PREPARING = "update_preparing"
    UPDATE_READY = "update_ready"
    UPDATE_ERROR = "update_error"


@dataclass(frozen=True)
class UiEvent:
    kind: UiEventKind
    payload: Any = None
    traceback_text: str | None = None


class TranscriptionController:
    """Runs application work without depending on Tkinter.

    The GUI only consumes typed events from ``events``.  This keeps all Tk calls
    on the main thread and makes the worker lifecycle testable without a display.
    """

    def __init__(
        self,
        *,
        transcriber: Callable[..., object] = transcribe_media,
        gpu_detector: Callable[[], object] = detect_gpu_status,
    ) -> None:
        self.events: queue.Queue[UiEvent] = queue.Queue()
        self._transcriber = transcriber
        self._gpu_detector = gpu_detector
        self._worker: threading.Thread | None = None
        self._gpu_worker: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._lock = threading.Lock()

    @property
    def is_busy(self) -> bool:
        worker = self._worker
        return bool(worker and worker.is_alive())

    def refresh_gpu_status(self) -> bool:
        with self._lock:
            if self._gpu_worker and self._gpu_worker.is_alive():
                return False
            self._gpu_worker = threading.Thread(
                target=self._detect_gpu,
                name="gpu-status",
                daemon=True,
            )
            self._gpu_worker.start()
        return True

    def start(self, media_path: Path, options: TranscriptionOptions) -> bool:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return False
            self._cancel_event = threading.Event()
            self._worker = threading.Thread(
                target=self._transcribe,
                args=(Path(media_path), options, self._cancel_event),
                name="transcription",
                # A non-daemon worker is allowed to finish rollback/cleanup even
                # when the Tk window has already closed after its grace period.
                daemon=False,
            )
            self._worker.start()
        return True

    def cancel(self) -> bool:
        if not self.is_busy:
            return False
        self._cancel_event.set()
        return True

    def shutdown(self, timeout: float = 0.0) -> bool:
        self._cancel_event.set()
        worker = self._worker
        if worker and timeout > 0:
            worker.join(timeout)
        return not self.is_busy

    def _detect_gpu(self) -> None:
        try:
            status = self._gpu_detector()
            detail = status.user_summary
            if status.nvidia_detected and not status.ctranslate2_cuda_available:
                detail += " CPU-Fallback bleibt verfuegbar."
            self.events.put(UiEvent(UiEventKind.GPU_STATUS, detail))
        except Exception as exc:
            trace = traceback.format_exc()
            print(trace, file=sys.stderr, end="")
            self.events.put(
                UiEvent(
                    UiEventKind.GPU_ERROR,
                    f"GPU-Status konnte nicht ermittelt werden: {exc}",
                    trace,
                )
            )

    def _transcribe(
        self,
        media_path: Path,
        options: TranscriptionOptions,
        cancel_event: threading.Event,
    ) -> None:
        try:
            kwargs: dict[str, object] = {
                "progress": lambda message: self.events.put(
                    UiEvent(UiEventKind.LOG, str(message))
                )
            }
            parameters = inspect.signature(self._transcriber).parameters
            if "cancel_event" in parameters:
                kwargs["cancel_event"] = cancel_event
            elif "cancellation_event" in parameters:
                kwargs["cancellation_event"] = cancel_event

            result = self._transcriber(media_path, options, **kwargs)
            self.events.put(UiEvent(UiEventKind.DONE, result))
        except TranscriptionCancelled:
            trace = traceback.format_exc()
            print(trace, file=sys.stderr, end="")
            self.events.put(UiEvent(UiEventKind.CANCELLED, "Transkription abgebrochen.", trace))
        except Exception as exc:
            trace = traceback.format_exc()
            print(trace, file=sys.stderr, end="")
            if cancel_event.is_set():
                self.events.put(UiEvent(UiEventKind.CANCELLED, "Transkription abgebrochen.", trace))
            else:
                if isinstance(exc, TranscriberUserError):
                    message = str(exc)
                else:
                    message = f"Unerwarteter Fehler: {exc}"
                self.events.put(UiEvent(UiEventKind.ERROR, message, trace))


class UpdateController:
    """Runs release checks and preparation without accessing Tkinter."""

    def __init__(self, *, service: UpdateService | None = None) -> None:
        self.events: queue.Queue[UiEvent] = queue.Queue()
        self.service = service or UpdateService()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_busy(self) -> bool:
        return bool(self._worker and self._worker.is_alive())

    def check(self) -> bool:
        return self._start_worker(self._check, "update-check")

    def prepare(self, candidate: UpdateCandidate) -> bool:
        return self._start_worker(lambda: self._prepare(candidate), "update-prepare")

    def _start_worker(self, target: Callable[[], None], name: str) -> bool:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return False
            # Preparation may run pip, model download and smoke checks.  Keeping
            # the worker non-daemon prevents an abrupt process teardown from
            # leaving a half-built candidate or a permanent lock behind.
            self._worker = threading.Thread(target=target, name=name, daemon=False)
            self._worker.start()
            return True

    def _check(self) -> None:
        self.events.put(UiEvent(UiEventKind.UPDATE_CHECKING, "Suche nach Updates..."))
        try:
            candidate = self.service.check()
            kind = UiEventKind.UPDATE_AVAILABLE if candidate else UiEventKind.UPDATE_CURRENT
            self.events.put(UiEvent(kind, candidate))
        except NoStableReleaseError as exc:
            self.events.put(UiEvent(UiEventKind.UPDATE_NO_RELEASE, str(exc)))
        except Exception as exc:
            trace = traceback.format_exc()
            print(trace, file=sys.stderr, end="")
            self.events.put(UiEvent(UiEventKind.UPDATE_ERROR, str(exc), trace))

    def _prepare(self, candidate: UpdateCandidate) -> None:
        self.events.put(UiEvent(UiEventKind.UPDATE_PREPARING, "Update wird vorbereitet..."))
        try:
            path = self.service.prepare(
                candidate,
                progress=lambda message: self.events.put(UiEvent(UiEventKind.LOG, message)),
            )
            self.events.put(UiEvent(UiEventKind.UPDATE_READY, (candidate, path)))
        except Exception as exc:
            trace = traceback.format_exc()
            print(trace, file=sys.stderr, end="")
            self.events.put(UiEvent(UiEventKind.UPDATE_ERROR, str(exc), trace))


class TranscriberGui(tk.Tk):
    _CLOSE_TIMEOUT_SECONDS = 5.0

    def __init__(
        self,
        controller: TranscriptionController | None = None,
        update_controller: UpdateController | None = None,
    ) -> None:
        super().__init__()
        self.title("Local AI Audio/Video Transcriber")
        self.geometry("880x620")
        self.minsize(760, 520)

        self._controller = controller or TranscriptionController()
        self._update_controller = update_controller or UpdateController()
        self._manual_update_request = False
        self._transcribing = False
        self._update_phase: UiEventKind | None = None
        self._closing = False
        self._close_deadline = 0.0

        self.video_path = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.quality = tk.StringVar(value=QUALITY_PROFILE_LABELS[DEFAULT_QUALITY_PROFILE_ID])
        self.language = tk.StringVar(value="Automatisch erkennen")
        self.gpu_status = tk.StringVar(value="GPU-Status wird geprueft...")
        self.output_mode = tk.StringVar(
            value="Ausgabe: Zeitstempel ohne Sprecher. Sprecherabschnitte: lokaler Fallback."
        )
        self.status = tk.StringVar(value="Bereit.")

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._controller.refresh_gpu_status()
        self.after(100, self._drain_queue)
        if self._update_controller.service.is_configured:
            self.after(1500, self._check_updates_automatically)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=16)
        root.grid(row=0, column=0, sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(9, weight=1)

        ttk.Label(root, text="Audio- oder Videodatei").grid(row=0, column=0, sticky="w", pady=(0, 4))
        ttk.Entry(root, textvariable=self.video_path).grid(
            row=1, column=0, columnspan=2, sticky="ew", padx=(0, 8)
        )
        ttk.Button(root, text="Datei auswaehlen", command=self._choose_media).grid(
            row=1, column=2, sticky="ew"
        )

        ttk.Label(root, text="Ausgabeordner").grid(row=2, column=0, sticky="w", pady=(14, 4))
        ttk.Entry(root, textvariable=self.output_dir).grid(
            row=3, column=0, columnspan=2, sticky="ew", padx=(0, 8)
        )
        ttk.Button(root, text="Ordner waehlen", command=self._choose_output_dir).grid(
            row=3, column=2, sticky="ew"
        )

        ttk.Label(root, text="Qualitaet").grid(row=4, column=0, sticky="w", pady=(14, 4))
        ttk.Combobox(
            root,
            textvariable=self.quality,
            values=list(QUALITY_PROFILE_LABELS.values()),
            state="readonly",
        ).grid(row=5, column=0, sticky="ew", padx=(0, 8))

        ttk.Label(root, text="Sprache").grid(row=4, column=1, sticky="w", pady=(14, 4))
        ttk.Combobox(
            root,
            textvariable=self.language,
            values=list(LANGUAGE_CHOICES.keys()),
            state="readonly",
        ).grid(row=5, column=1, sticky="ew", padx=(0, 8))

        action_frame = ttk.Frame(root)
        action_frame.grid(row=5, column=2, sticky="ew")
        action_frame.columnconfigure(0, weight=1)
        self.start_button = ttk.Button(
            action_frame, text="Transkript erstellen", command=self._start_transcription
        )
        self.start_button.grid(row=0, column=0, sticky="ew")
        self.cancel_button = ttk.Button(
            action_frame, text="Abbrechen", command=self._cancel_transcription, state="disabled"
        )
        self.cancel_button.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.update_button = ttk.Button(
            action_frame, text="Nach Updates suchen", command=self._check_updates_manually
        )
        self.update_button.grid(row=2, column=0, sticky="ew", pady=(4, 0))

        ttk.Label(root, textvariable=self.gpu_status).grid(
            row=6, column=0, columnspan=3, sticky="w", pady=(16, 4)
        )
        ttk.Label(root, textvariable=self.output_mode).grid(
            row=7, column=0, columnspan=3, sticky="w"
        )
        ttk.Label(root, textvariable=self.status).grid(
            row=8, column=0, columnspan=3, sticky="w", pady=(14, 4)
        )

        self.progress = ttk.Progressbar(root, mode="indeterminate")
        self.progress.grid(row=9, column=0, columnspan=3, sticky="ew", pady=(0, 8))

        ttk.Label(root, text="Meldungen").grid(row=10, column=0, sticky="w", pady=(8, 4))
        log_frame = ttk.Frame(root)
        log_frame.grid(row=11, column=0, columnspan=3, sticky="nsew")
        root.rowconfigure(11, weight=1)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, height=14, wrap="word")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scroll.set)
        self._log("Bereit. Bitte Audio- oder Videodatei auswaehlen und Transkript erstellen.")

    def _choose_media(self) -> None:
        all_patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_MEDIA_EXTENSIONS))
        audio_patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_AUDIO_EXTENSIONS))
        video_patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_VIDEO_EXTENSIONS))
        selected = filedialog.askopenfilename(
            title="Audio- oder Videodatei auswaehlen",
            filetypes=[
                ("Audio- und Videodateien", all_patterns),
                ("Audiodateien", audio_patterns),
                ("Videodateien", video_patterns),
                ("Alle Dateien", "*.*"),
            ],
        )
        if selected:
            self.video_path.set(selected)
            if not self.output_dir.get():
                self.output_dir.set(str(Path(selected).parent))

    def _choose_output_dir(self) -> None:
        selected = filedialog.askdirectory(title="Ausgabeordner waehlen")
        if selected:
            self.output_dir.set(selected)

    def _start_transcription(self) -> None:
        if self._controller.is_busy:
            return
        if self._update_phase is UiEventKind.UPDATE_PREPARING:
            messagebox.showinfo(
                "Update wird vorbereitet",
                "Bitte warten Sie, bis die Updatevorbereitung abgeschlossen ist.",
            )
            return
        video = self.video_path.get().strip()
        if not video:
            messagebox.showwarning("Keine Datei", "Bitte waehlen Sie zuerst eine Audio- oder Videodatei aus.")
            return

        output_dir = self.output_dir.get().strip() or str(Path(video).parent)
        label_to_id = {label: profile_id for profile_id, label in QUALITY_PROFILE_LABELS.items()}
        options = TranscriptionOptions(
            quality_profile=label_to_id.get(self.quality.get(), DEFAULT_QUALITY_PROFILE_ID),
            language_code=LANGUAGE_CHOICES.get(self.language.get()),
            output_dir=Path(output_dir),
            prefer_gpu=True,
        )
        if not self._controller.start(Path(video), options):
            return

        self._transcribing = True
        self._sync_actions()
        self.cancel_button.configure(state="normal")
        self.progress.start(12)
        self.status.set("Transkription laeuft...")
        self._log("Transkription gestartet.")

    def _cancel_transcription(self) -> None:
        if self._controller.cancel():
            self.cancel_button.configure(state="disabled")
            self.status.set("Abbruch wird vorbereitet...")
            self._log("Abbruch angefordert. Der aktuelle Verarbeitungsschritt wird beendet.")

    def _check_updates_automatically(self) -> None:
        if self._update_controller.check():
            self._manual_update_request = False
            self._set_update_phase(UiEventKind.UPDATE_CHECKING)

    def _check_updates_manually(self) -> None:
        self._manual_update_request = True
        if self._update_controller.check():
            self._set_update_phase(UiEventKind.UPDATE_CHECKING)
        else:
            self._log("Eine Updatepruefung laeuft bereits.")

    def _drain_queue(self) -> None:
        try:
            while True:
                try:
                    event = self._controller.events.get_nowait()
                except queue.Empty:
                    try:
                        event = self._update_controller.events.get_nowait()
                    except queue.Empty:
                        break
                try:
                    self._handle_event(event)
                except Exception:
                    trace = traceback.format_exc()
                    print(trace, file=sys.stderr, end="")
                    self._log("Eine interne UI-Meldung konnte nicht verarbeitet werden.")
                    self._log(trace)
        finally:
            if not self._closing:
                self.after(100, self._drain_queue)

    def _handle_event(self, event: UiEvent) -> None:
        if not isinstance(event, UiEvent):
            raise TypeError(f"Ungueltiges UI-Ereignis: {event!r}")
        if event.kind is UiEventKind.LOG:
            self._log(str(event.payload))
            self.status.set(str(event.payload))
        elif event.kind is UiEventKind.GPU_STATUS:
            self.gpu_status.set(str(event.payload))
            self._log(str(event.payload))
        elif event.kind is UiEventKind.GPU_ERROR:
            self.gpu_status.set(str(event.payload))
            self._log(str(event.payload))
            if event.traceback_text:
                self._log(event.traceback_text)
        elif event.kind is UiEventKind.DONE:
            self._set_idle("Fertig.")
            self._log(f"Fertig. Datei: {event.payload.output_path}")
            self._log(f"ASR-Modus: {event.payload.device}, {event.payload.compute_type}")
            messagebox.showinfo(
                "Transkript erstellt",
                f"Das Transkript wurde gespeichert:\n{event.payload.output_path}",
            )
        elif event.kind is UiEventKind.ERROR:
            self._set_idle("Fehler.")
            self._log(str(event.payload))
            if event.traceback_text:
                self._log(event.traceback_text)
            messagebox.showerror("Transkription fehlgeschlagen", str(event.payload))
        elif event.kind is UiEventKind.CANCELLED:
            self._set_idle("Abgebrochen.")
            self._log(str(event.payload))
        elif event.kind is UiEventKind.UPDATE_CHECKING:
            self._set_update_phase(UiEventKind.UPDATE_CHECKING)
            self._log(str(event.payload))
        elif event.kind is UiEventKind.UPDATE_CURRENT:
            self._set_update_phase(None)
            if not self._transcribing:
                self.status.set("Die Anwendung ist aktuell.")
            self._log("Keine neuere stabile Version verfuegbar.")
            if self._manual_update_request:
                messagebox.showinfo("Keine Updates", "Sie verwenden bereits die aktuelle Version.")
            self._manual_update_request = False
        elif event.kind is UiEventKind.UPDATE_NO_RELEASE:
            self._set_update_phase(None)
            if not self._transcribing:
                self.status.set("Noch kein stabiles Update veroeffentlicht.")
            self._log(str(event.payload))
            if self._manual_update_request:
                messagebox.showinfo(
                    "Noch kein Release",
                    "Fuer diese Anwendung wurde noch kein stabiles Update veroeffentlicht.",
                )
            self._manual_update_request = False
        elif event.kind is UiEventKind.UPDATE_AVAILABLE:
            self._set_update_phase(None)
            candidate = event.payload
            if not isinstance(candidate, UpdateCandidate):
                raise TypeError("Ungueltiger Updatekandidat")
            self._log(f"Version {candidate.manifest.version} ist verfuegbar.")
            if self._controller.is_busy:
                messagebox.showinfo(
                    "Update verfuegbar",
                    "Ein Update ist verfuegbar. Bitte beenden Sie zuerst die laufende Transkription.",
                )
            else:
                notes = candidate.manifest.release_notes.strip()
                confirmed = messagebox.askyesno(
                    "Update verfuegbar",
                    f"Version {candidate.manifest.version} ist verfuegbar.\n\n"
                    f"Aenderungen:\n{notes}\n\n"
                    "Soll das signierte Update jetzt heruntergeladen und vorbereitet werden?",
                )
                if confirmed:
                    self._manual_update_request = True
                    if self._update_controller.prepare(candidate):
                        self._set_update_phase(UiEventKind.UPDATE_PREPARING)
                    else:
                        self._update_failed("Die Updatevorbereitung konnte nicht gestartet werden.")
                else:
                    self._log("Update wurde nicht installiert.")
                    self._manual_update_request = False
            if self._controller.is_busy:
                self._manual_update_request = False
        elif event.kind is UiEventKind.UPDATE_PREPARING:
            self._set_update_phase(UiEventKind.UPDATE_PREPARING)
            self.progress.start(12)
            self.status.set(str(event.payload))
        elif event.kind is UiEventKind.UPDATE_READY:
            self.progress.stop()
            candidate, path = event.payload
            if self._controller.is_busy:
                self._set_update_phase(None)
                self.status.set("Update wartet; Transkription laeuft.")
                messagebox.showerror(
                    "Update zurueckgestellt",
                    "Die Anwendung arbeitet noch an einer Transkription. Das Update wurde nicht aktiviert.",
                )
                self._manual_update_request = False
                return
            self.status.set("Update ist geprueft und bereit.")
            messagebox.showinfo(
                "Update wird installiert",
                "Das Update wurde vollstaendig geprueft. Die Anwendung wird nun geschlossen, "
                "aktualisiert und automatisch neu gestartet.",
            )
            try:
                launch_activation_helper(path, candidate.manifest)
            except OSError as exc:
                self._update_failed(f"Der Updatehelfer konnte nicht gestartet werden: {exc}")
            else:
                self.destroy()
        elif event.kind is UiEventKind.UPDATE_ERROR:
            if event.traceback_text:
                self._log(event.traceback_text)
            self._update_failed(str(event.payload))

    def _update_failed(self, message: str) -> None:
        self._set_update_phase(None)
        if not self._transcribing:
            self.progress.stop()
            self.status.set("Update fehlgeschlagen. Die Anwendung bleibt nutzbar.")
        self._log(f"Update: {message}")
        if self._manual_update_request:
            messagebox.showerror("Update nicht moeglich", message)
        self._manual_update_request = False

    def _set_update_phase(self, phase: UiEventKind | None) -> None:
        self._update_phase = phase
        self._sync_actions()

    def _sync_actions(self) -> None:
        preparing = self._update_phase is UiEventKind.UPDATE_PREPARING
        self.start_button.configure(state="disabled" if self._transcribing or preparing else "normal")
        self.update_button.configure(state="normal" if self._update_phase is None else "disabled")

    def _set_idle(self, status: str) -> None:
        self.progress.stop()
        self._transcribing = False
        self._sync_actions()
        self.cancel_button.configure(state="disabled")
        self.status.set(status)

    def _on_close(self) -> None:
        if self._closing:
            return
        if self._update_controller.is_busy:
            messagebox.showinfo(
                "Update wird vorbereitet",
                "Die Anwendung kann erst geschlossen werden, wenn die sichere Updatevorbereitung abgeschlossen ist.",
            )
            return
        if not self._controller.is_busy:
            self.destroy()
            return
        if not messagebox.askyesno(
            "Transkription abbrechen",
            "Die Transkription laeuft noch. Moechten Sie sie abbrechen und die App schliessen?",
        ):
            return
        self._closing = True
        self._close_deadline = time.monotonic() + self._CLOSE_TIMEOUT_SECONDS
        self._controller.cancel()
        self.status.set("Transkription wird abgebrochen...")
        self._wait_for_close()

    def _wait_for_close(self) -> None:
        if not self._controller.is_busy:
            self._controller.shutdown(timeout=0.1)
            self.destroy()
            return
        if time.monotonic() >= self._close_deadline:
            self.status.set(
                "Abbruch wartet auf den aktuellen Modellschritt; die App schliesst danach sicher."
            )
            self._close_deadline = time.monotonic() + self._CLOSE_TIMEOUT_SECONDS
        self.after(100, self._wait_for_close)

    def _log(self, message: str) -> None:
        self.log_text.insert("end", message.rstrip() + "\n")
        self.log_text.see("end")


def main(*, on_started: Callable[[], None] | None = None) -> None:
    app = TranscriberGui()
    if on_started is not None:
        app.after(0, on_started)
    app.mainloop()
