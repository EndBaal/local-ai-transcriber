from __future__ import annotations

import argparse
import subprocess
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from . import __version__
from .config import DEFAULT_MODEL_DIR, PROJECT_ROOT
from .errors import TranscriberUserError
from .ffmpeg_tools import check_ffmpeg_available, extract_audio_chunks
from .formatting import build_unique_output_path, format_timestamp
from .gpu import detect_gpu_status
from .model_manager import is_cuda_runtime_error, model_files_present
from .pipeline import validate_input_media


class CheckStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class Check:
    name: str
    status: CheckStatus
    detail: str

    @property
    def ok(self) -> bool:
        return self.status is not CheckStatus.FAIL


def _write_utf8_probe(output_dir: Path) -> Path:
    path = build_unique_output_path(Path("utf8_probe.mp4"), output_dir)
    path.write_text(
        "[00:00:00 - 00:00:02] Umlaut-Test: ae oe ue ss, Euro, UTF-8.\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def run_checks(*, with_media: bool, allow_missing_model: bool = False) -> list[Check]:
    checks: list[Check] = [
        Check("Paket importierbar", CheckStatus.PASS, f"Version {__version__}")
    ]

    try:
        import tkinter

        tkinter.Tcl()
        checks.append(Check("Tkinter importierbar", CheckStatus.PASS, "Tcl/Tk verfuegbar"))
    except Exception as exc:
        checks.append(Check("Tkinter importierbar", CheckStatus.FAIL, str(exc)))

    required_files = [
        PROJECT_ROOT / "setup_windows.ps1",
        PROJECT_ROOT / "Start_Transcriber.vbs",
        PROJECT_ROOT / "Start_Transcriber.bat",
        PROJECT_ROOT / "create_desktop_shortcut.ps1",
        PROJECT_ROOT / "constraints-windows.txt",
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "README.md",
    ]
    missing = [str(path.name) for path in required_files if not path.is_file()]
    checks.append(
        Check(
            "Projektdateien vorhanden",
            CheckStatus.PASS if not missing else CheckStatus.FAIL,
            "OK" if not missing else "Fehlt: " + ", ".join(missing),
        )
    )

    timestamp = format_timestamp(3723.5)
    checks.append(
        Check(
            "Zeitstempel-Format",
            CheckStatus.PASS if timestamp == "01:02:03.500" else CheckStatus.FAIL,
            timestamp,
        )
    )

    try:
        with tempfile.TemporaryDirectory(prefix="transcriber_smoke_") as raw_temp_dir:
            temp_dir = Path(raw_temp_dir)
            existing = temp_dir / "video_transcript.txt"
            existing.write_text("nicht ueberschreiben", encoding="utf-8")
            candidate = build_unique_output_path(Path("video.mp4"), temp_dir)
            checks.append(
                Check(
                    "Ueberschreibschutz",
                    CheckStatus.PASS
                    if candidate != existing and not candidate.exists()
                    else CheckStatus.FAIL,
                    str(candidate.name),
                )
            )

            utf8_path = _write_utf8_probe(temp_dir)
            read_back = utf8_path.read_text(encoding="utf-8")
            checks.append(
                Check(
                    "UTF-8-TXT-Ausgabe",
                    CheckStatus.PASS if "Umlaut-Test" in read_back else CheckStatus.FAIL,
                    utf8_path.name,
                )
            )
    except Exception as exc:
        checks.append(Check("Dateiausgabe", CheckStatus.FAIL, str(exc)))

    try:
        validate_input_media(Path("nicht_vorhanden.mp3"))
        checks.append(Check("Fehlende Datei wird abgefangen", CheckStatus.FAIL, "Keine Exception"))
    except TranscriberUserError as exc:
        checks.append(Check("Fehlende Datei wird abgefangen", CheckStatus.PASS, exc.message))

    try:
        model_present = model_files_present(DEFAULT_MODEL_DIR)
    except TypeError:
        model_present = model_files_present()
    except Exception as exc:
        checks.append(Check("Lokales ASR-Modell", CheckStatus.WARN, str(exc)))
        model_present = None
    if model_present is not None:
        checks.append(
            Check(
                "Lokales ASR-Modell",
                CheckStatus.PASS
                if model_present
                else (CheckStatus.WARN if allow_missing_model else CheckStatus.FAIL),
                str(DEFAULT_MODEL_DIR)
                if model_present
                else "Fehlt oder ist unvollstaendig; Download erforderlich.",
            )
        )

    try:
        ffmpeg_ok, ffmpeg_detail = check_ffmpeg_available()
        checks.append(
            Check(
                "FFmpeg verfuegbar",
                CheckStatus.PASS if ffmpeg_ok else CheckStatus.FAIL,
                ffmpeg_detail,
            )
        )
    except Exception as exc:
        ffmpeg_ok = False
        checks.append(Check("FFmpeg verfuegbar", CheckStatus.FAIL, str(exc)))

    try:
        gpu = detect_gpu_status()
        gpu_ready = gpu.can_use_cuda
        checks.append(
            Check(
                "GPU-Beschleunigung",
                CheckStatus.PASS if gpu_ready else CheckStatus.WARN,
                gpu.user_summary + ("" if gpu_ready else " CPU-Betrieb bleibt moeglich."),
            )
        )
    except Exception as exc:
        checks.append(Check("GPU-Beschleunigung", CheckStatus.WARN, str(exc)))

    cuda_classified = is_cuda_runtime_error(
        RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
    )
    checks.append(
        Check(
            "CUDA-Fehlerklassifizierung",
            CheckStatus.PASS if cuda_classified else CheckStatus.FAIL,
            "Bekannter CUDA-Ladefehler wird fuer den CPU-Fallback erkannt.",
        )
    )

    if with_media:
        checks.append(_check_media_extraction(ffmpeg_ok))
    return checks


def _check_media_extraction(ffmpeg_ok: bool) -> Check:
    if not ffmpeg_ok:
        return Check(
            "Audioextraktion aus Testvideo",
            CheckStatus.FAIL,
            "FFmpeg fehlt, daher kein lokaler Medientest moeglich.",
        )
    try:
        from .ffmpeg_tools import get_ffmpeg_exe

        with tempfile.TemporaryDirectory(prefix="transcriber_media_") as raw_temp_dir:
            temp_dir = Path(raw_temp_dir)
            sample = temp_dir / "sample.mp4"
            result = subprocess.run(
                [
                    get_ffmpeg_exe(),
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=1000:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=size=320x180:duration=1:rate=25",
                    "-shortest",
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "aac",
                    str(sample),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if result.returncode != 0:
                return Check(
                    "Audioextraktion aus Testvideo",
                    CheckStatus.FAIL,
                    (result.stderr or result.stdout)[-1000:],
                )
            chunks = extract_audio_chunks(
                sample,
                temp_dir,
                chunk_seconds=30,
                progress=lambda _: None,
            )
            return Check(
                "Audioextraktion aus Testvideo",
                CheckStatus.PASS if chunks else CheckStatus.FAIL,
                f"{len(chunks)} Chunk(s)",
            )
    except Exception as exc:
        return Check("Audioextraktion aus Testvideo", CheckStatus.FAIL, str(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local smoke checks.")
    parser.add_argument(
        "--with-media",
        action="store_true",
        help="Create a tiny local media file with FFmpeg and test audio extraction.",
    )
    parser.add_argument(
        "--allow-missing-model",
        action="store_true",
        help="Treat a deliberately skipped model download as a warning.",
    )
    args = parser.parse_args()

    checks = run_checks(
        with_media=args.with_media,
        allow_missing_model=args.allow_missing_model,
    )
    for check in checks:
        print(f"{check.status.value}: {check.name} - {check.detail}")

    failed = [check for check in checks if check.status is CheckStatus.FAIL]
    warned = [check for check in checks if check.status is CheckStatus.WARN]
    if failed:
        print(f"\n{len(failed)} Check(s) fehlgeschlagen; {len(warned)} Warnung(en).")
        return 1

    print(f"\nAlle Pflichtchecks bestanden; {len(warned)} Warnung(en).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
