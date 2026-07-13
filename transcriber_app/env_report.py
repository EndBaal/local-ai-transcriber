from __future__ import annotations

import argparse
import platform
import sys
from dataclasses import dataclass
from enum import Enum

from .ffmpeg_tools import check_ffmpeg_available
from .gpu import detect_gpu_status
from .model_manager import model_files_present


class DiagnosticStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class Diagnostic:
    name: str
    status: DiagnosticStatus
    detail: str


def collect_diagnostics(*, require_gpu: bool = False) -> list[Diagnostic]:
    diagnostics = [
        Diagnostic("Python", DiagnosticStatus.PASS, sys.version.split()[0]),
        Diagnostic("System", DiagnosticStatus.PASS, platform.platform()),
    ]

    try:
        import tkinter

        patchlevel = tkinter.Tcl().eval("info patchlevel")
        diagnostics.append(Diagnostic("Tkinter", DiagnosticStatus.PASS, f"Tcl/Tk {patchlevel}"))
    except Exception as exc:
        diagnostics.append(Diagnostic("Tkinter", DiagnosticStatus.FAIL, str(exc)))

    try:
        ffmpeg_ok, ffmpeg_summary = check_ffmpeg_available()
        diagnostics.append(
            Diagnostic(
                "FFmpeg",
                DiagnosticStatus.PASS if ffmpeg_ok else DiagnosticStatus.FAIL,
                ffmpeg_summary,
            )
        )
    except Exception as exc:
        diagnostics.append(Diagnostic("FFmpeg", DiagnosticStatus.FAIL, str(exc)))

    try:
        gpu = detect_gpu_status()
        optional_status = DiagnosticStatus.FAIL if require_gpu else DiagnosticStatus.WARN
        diagnostics.append(
            Diagnostic(
                "NVIDIA",
                DiagnosticStatus.PASS if gpu.nvidia_detected else optional_status,
                gpu.nvidia_summary,
            )
        )
        diagnostics.append(
            Diagnostic(
                "CUDA-DLLs",
                DiagnosticStatus.PASS
                if gpu.cuda_libraries_available
                else optional_status,
                gpu.cuda_libraries_summary,
            )
        )
        diagnostics.append(
            Diagnostic(
                "CTranslate2 CUDA",
                DiagnosticStatus.PASS
                if gpu.ctranslate2_cuda_available
                else optional_status,
                gpu.ctranslate2_summary,
            )
        )
    except Exception as exc:
        diagnostics.append(Diagnostic(
            "GPU-Erkennung",
            DiagnosticStatus.FAIL if require_gpu else DiagnosticStatus.WARN,
            f"Pruefung fehlgeschlagen: {exc}",
        ))

    try:
        model_present = model_files_present()
        diagnostics.append(
            Diagnostic(
                "Lokales ASR-Modell",
                DiagnosticStatus.PASS if model_present else DiagnosticStatus.WARN,
                "Vollstaendig vorhanden" if model_present else "Fehlt oder ist unvollstaendig",
            )
        )
    except Exception as exc:
        diagnostics.append(Diagnostic("Lokales ASR-Modell", DiagnosticStatus.WARN, str(exc)))
    return diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(description="Report local runtime capabilities.")
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Treat missing NVIDIA/CUDA support as an error.",
    )
    args = parser.parse_args()
    print("Local AI Transcriber - Umgebungsbericht")
    diagnostics = collect_diagnostics(require_gpu=args.require_gpu)
    for diagnostic in diagnostics:
        print(f"{diagnostic.status.value}: {diagnostic.name} - {diagnostic.detail}")

    failed = sum(item.status is DiagnosticStatus.FAIL for item in diagnostics)
    warned = sum(item.status is DiagnosticStatus.WARN for item in diagnostics)
    print(f"\nErgebnis: {failed} Fehler, {warned} Warnung(en).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
