from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from .config import DEFAULT_MODEL_DIR
from .errors import TranscriberUserError
from .gpu import GpuStatus, activate_cuda_runtime, detect_gpu_status


ProgressCallback = Callable[[str], None]

# Files required by the converted faster-whisper model. JSON parsing catches truncated
# metadata while conservative sizes avoid accepting empty/placeholder downloads.
MODEL_FILE_REQUIREMENTS: dict[str, int] = {
    "model.bin": 1_000_000,
    "config.json": 2,
    "preprocessor_config.json": 2,
    "tokenizer.json": 2,
    "vocabulary.json": 2,
}
JSON_MODEL_TYPES: dict[str, type] = {
    "config.json": dict,
    "preprocessor_config.json": dict,
    "tokenizer.json": dict,
    "vocabulary.json": list,
}
MODEL_MANIFEST_FILENAME = "model_manifest.json"


@dataclass
class LoadedAsrModel:
    model: object
    device: str
    compute_type: str
    gpu_summary: str


def is_cuda_runtime_error(exc: BaseException) -> bool:
    """Classify only errors carrying a CUDA/CTranslate2-specific runtime marker."""

    message = str(exc).casefold()
    markers = (
        "cuda",
        "cublas",
        "cudnn",
        "cufft",
        "curand",
        "cusparse",
        "nvrtc",
        "nvidia",
        "ctranslate2",
    )
    return any(marker in message for marker in markers)


def _invalid_model_files(
    model_dir: Path,
    *,
    require_completion_marker: bool = False,
    expected_revision: str | None = None,
    verify_hashes: bool = False,
) -> list[str]:
    invalid: list[str] = []
    for filename, minimum_size in MODEL_FILE_REQUIREMENTS.items():
        path = model_dir / filename
        try:
            if not path.is_file():
                invalid.append(f"{filename} fehlt")
                continue
            if path.stat().st_size < minimum_size:
                invalid.append(f"{filename} ist unvollstaendig")
                continue
            if filename in JSON_MODEL_TYPES:
                with path.open("r", encoding="utf-8") as file:
                    value = json.load(file)
                if not isinstance(value, JSON_MODEL_TYPES[filename]) or not value:
                    invalid.append(f"{filename} enthaelt keine gueltigen Modelldaten")
        except (OSError, UnicodeError, json.JSONDecodeError):
            invalid.append(f"{filename} ist nicht lesbar oder beschaedigt")

    manifest_path = model_dir / MODEL_MANIFEST_FILENAME
    if manifest_path.exists() or require_completion_marker:
        try:
            if not manifest_path.is_file():
                invalid.append(f"{MODEL_MANIFEST_FILENAME} fehlt")
            else:
                with manifest_path.open("r", encoding="utf-8") as file:
                    manifest = json.load(file)
                required_values = ("repo_id", "revision", "completed_at")
                if not isinstance(manifest, dict) or any(
                    not isinstance(manifest.get(key), str) or not manifest[key].strip()
                    for key in required_values
                ):
                    invalid.append(f"{MODEL_MANIFEST_FILENAME} ist ungueltig")
                elif expected_revision and manifest["revision"] != expected_revision:
                    invalid.append(
                        f"{MODEL_MANIFEST_FILENAME} hat eine andere Revision"
                    )
                else:
                    files = manifest.get("files")
                    if not isinstance(files, dict):
                        invalid.append(f"{MODEL_MANIFEST_FILENAME} enthaelt keine Dateiliste")
                    else:
                        for filename in MODEL_FILE_REQUIREMENTS:
                            entry = files.get(filename)
                            path = model_dir / filename
                            if not isinstance(entry, dict):
                                invalid.append(
                                    f"{MODEL_MANIFEST_FILENAME} kennt {filename} nicht"
                                )
                                continue
                            try:
                                size_matches = entry.get("size") == path.stat().st_size
                            except OSError:
                                size_matches = False
                            if not size_matches:
                                invalid.append(f"{filename} hat nicht die erwartete Groesse")
                            expected_hash = entry.get("sha256")
                            if (
                                not isinstance(expected_hash, str)
                                or len(expected_hash) != 64
                            ):
                                invalid.append(f"{filename} hat keinen gueltigen SHA256-Wert")
                            elif verify_hashes and _sha256_file(path) != expected_hash:
                                invalid.append(f"{filename} hat eine falsche SHA256-Pruefsumme")
        except (OSError, UnicodeError, json.JSONDecodeError):
            invalid.append(f"{MODEL_MANIFEST_FILENAME} ist nicht lesbar oder beschaedigt")
    return invalid


def model_files_present(
    model_dir: Path = DEFAULT_MODEL_DIR,
    *,
    require_completion_marker: bool = False,
    expected_revision: str | None = None,
    verify_hashes: bool = False,
) -> bool:
    model_dir = Path(model_dir)
    return model_dir.is_dir() and not _invalid_model_files(
        model_dir,
        require_completion_marker=require_completion_marker,
        expected_revision=expected_revision,
        verify_hashes=verify_hashes,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_model_file_inventory(model_dir: Path) -> dict[str, dict[str, int | str]]:
    model_dir = Path(model_dir)
    return {
        filename: {
            "size": (model_dir / filename).stat().st_size,
            "sha256": _sha256_file(model_dir / filename),
        }
        for filename in MODEL_FILE_REQUIREMENTS
    }


def require_local_model(model_dir: Path = DEFAULT_MODEL_DIR) -> None:
    model_dir = Path(model_dir)
    invalid = _invalid_model_files(model_dir) if model_dir.is_dir() else ["Modellordner fehlt"]
    if invalid:
        raise TranscriberUserError(
            "Das lokale Speech-to-Text-Modell fehlt oder ist unvollstaendig.",
            details=(
                f"Erwarteter Ordner: {model_dir}\n"
                f"Pruefung: {', '.join(invalid)}\n"
                "Bitte fuehren Sie setup_windows.ps1 erneut aus. Das Setup laedt das Modell "
                "einmalig lokal herunter; danach kann die Kernfunktion offline laufen."
            ),
        )


def _import_whisper_model() -> type:
    try:
        from faster_whisper import WhisperModel
    except ModuleNotFoundError as exc:
        if exc.name == "faster_whisper":
            raise TranscriberUserError(
                "Die Transkriptionsbibliothek ist nicht installiert.",
                details=(
                    "Bitte fuehren Sie setup_windows.ps1 aus. Dadurch werden faster-whisper "
                    "und die benoetigten lokalen Python-Pakete installiert."
                ),
            ) from exc
        raise TranscriberUserError(
            "Eine Abhaengigkeit der Transkriptionsbibliothek fehlt.",
            details=str(exc),
        ) from exc
    except (ImportError, OSError) as exc:
        raise TranscriberUserError(
            "Die Transkriptionsbibliothek konnte nicht geladen werden.",
            details=str(exc),
        ) from exc
    return WhisperModel


def _does_not_support_local_files_only(exc: TypeError) -> bool:
    message = str(exc).casefold()
    return "local_files_only" in message and (
        "unexpected keyword" in message
        or "invalid keyword" in message
        or "got an unexpected" in message
    )


def _create_model(
    whisper_model: type,
    model_dir: Path,
    *,
    device: str,
    compute_type: str,
) -> object:
    try:
        return whisper_model(
            str(model_dir),
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
    except TypeError as exc:
        if not _does_not_support_local_files_only(exc):
            raise
        return whisper_model(
            str(model_dir),
            device=device,
            compute_type=compute_type,
        )


def _cpu_only_status() -> GpuStatus:
    return GpuStatus(
        nvidia_detected=False,
        nvidia_summary="GPU-Pruefung auf Wunsch uebersprungen.",
        ctranslate2_cuda_available=False,
        ctranslate2_summary="GPU-Pruefung auf Wunsch uebersprungen.",
        cuda_libraries_available=False,
        cuda_libraries_summary="GPU-Pruefung auf Wunsch uebersprungen.",
    )


def load_asr_model(
    *,
    model_dir: Path = DEFAULT_MODEL_DIR,
    progress: ProgressCallback,
    prefer_gpu: bool = True,
) -> LoadedAsrModel:
    model_dir = Path(model_dir)
    require_local_model(model_dir)
    whisper_model = _import_whisper_model()

    # CPU requests deliberately do not perform slow/hardware-mutating GPU probes.
    gpu_status = detect_gpu_status() if prefer_gpu else _cpu_only_status()
    attempts: list[tuple[str, str]] = []
    if prefer_gpu and gpu_status.can_use_cuda:
        activated, activation_summary = activate_cuda_runtime()
        if activated:
            attempts.append(("cuda", "float16"))
        else:
            gpu_status = replace(
                gpu_status,
                cuda_libraries_available=False,
                cuda_libraries_summary=activation_summary,
            )
            progress(
                "CUDA-Laufzeit konnte nicht aktiviert werden. Es wird CPU-Fallback genutzt. "
                + activation_summary
            )
    elif prefer_gpu and gpu_status.nvidia_detected:
        progress(gpu_status.user_summary)
    attempts.append(("cpu", "int8"))

    errors: list[str] = []
    for device, compute_type in attempts:
        progress(f"ASR-Modell wird geladen ({device}, {compute_type}).")
        try:
            model = _create_model(
                whisper_model,
                model_dir,
                device=device,
                compute_type=compute_type,
            )
        except Exception as exc:  # depends on the installed native runtime
            errors.append(f"{device}/{compute_type}: {exc}")
            if device == "cuda":
                progress(
                    "GPU-Laden fehlgeschlagen. Es wird automatisch auf CPU-Fallback gewechselt."
                )
                continue
            break

        if device == "cuda":
            progress("GPU-Beschleunigung ist fuer die Transkription aktiv.")
        else:
            progress("CPU-Fallback ist aktiv. Das ist langsamer, funktioniert aber lokal.")
        return LoadedAsrModel(
            model=model,
            device=device,
            compute_type=compute_type,
            gpu_summary=gpu_status.user_summary,
        )

    raise TranscriberUserError(
        "Das lokale ASR-Modell konnte weder auf GPU noch auf CPU geladen werden.",
        details="\n".join(errors[-5:]),
    )
