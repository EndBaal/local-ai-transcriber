from __future__ import annotations

import ctypes
import os
import shutil
import site
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path


REQUIRED_CUDA_DLL_GROUPS = (
    ("cublas64_12.dll",),
    ("cublasLt64_12.dll",),
    ("cudnn64_9.dll", "cudnn64_8.dll"),
)

_GPU_LOCK = threading.RLock()
_DLL_DIRECTORY_HANDLES: dict[Path, object] = {}
_CUDA_DLL_HANDLES: dict[Path, object] = {}
_GPU_STATUS_CACHE: GpuStatus | None = None
_CUDA_RUNTIME_CACHE: CudaRuntime | None = None


@dataclass(frozen=True)
class CudaRuntime:
    """A complete CUDA runtime selected from one trusted installation family."""

    directories: tuple[Path, ...]
    dll_paths: tuple[Path, ...]


@dataclass(frozen=True)
class GpuStatus:
    nvidia_detected: bool
    nvidia_summary: str
    ctranslate2_cuda_available: bool
    ctranslate2_summary: str
    cuda_libraries_available: bool
    cuda_libraries_summary: str

    @property
    def can_use_cuda(self) -> bool:
        """The single capability decision used by UI and model loading."""

        return (
            self.nvidia_detected
            and self.ctranslate2_cuda_available
            and self.cuda_libraries_available
        )

    @property
    def user_summary(self) -> str:
        if self.can_use_cuda:
            return f"GPU aktiv moeglich: {self.nvidia_summary}"
        if not self.nvidia_detected:
            return "Keine NVIDIA-GPU erkannt; CPU-Fallback wird genutzt."

        reasons: list[str] = []
        if not self.cuda_libraries_available:
            reasons.append(self.cuda_libraries_summary)
        if not self.ctranslate2_cuda_available:
            reasons.append(self.ctranslate2_summary)
        details = " ".join(reason for reason in reasons if reason)
        return f"NVIDIA erkannt, aber ASR-GPU ist nicht einsatzbereit. {details} CPU-Fallback wird genutzt."


def _canonical_directory(path: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return resolved if resolved.is_dir() else None


def _candidate_cuda_dirs() -> list[Path]:
    """Return trusted CUDA locations; arbitrary PATH/cwd entries are intentionally excluded."""

    candidates: list[Path] = []

    for key, value in os.environ.items():
        if key.upper().startswith("CUDA_PATH") and value:
            candidates.append(Path(value) / "bin")

    program_files = os.environ.get("ProgramFiles")
    if program_files:
        cuda_root = Path(program_files) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if cuda_root.is_dir():
            candidates.extend(sorted(cuda_root.glob("v*/bin"), reverse=True))

    candidates.extend(
        [
            Path(sys.prefix) / "Library" / "bin",
            Path(sys.prefix) / "Scripts",
        ]
    )
    candidates.extend(_python_nvidia_runtime_dirs())

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = _canonical_directory(candidate)
        if resolved is None:
            continue
        key = os.path.normcase(str(resolved))
        if key not in seen:
            seen.add(key)
            unique.append(resolved)
    return unique


def _python_nvidia_runtime_dirs() -> list[Path]:
    roots: list[Path] = []

    try:
        roots.extend(Path(path) for path in site.getsitepackages())
    except (AttributeError, OSError):
        pass

    try:
        roots.append(Path(site.getusersitepackages()))
    except (AttributeError, OSError):
        pass

    candidates: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        resolved_root = _canonical_directory(root)
        if resolved_root is None:
            continue
        nvidia_root = resolved_root / "nvidia"
        if not nvidia_root.is_dir():
            continue

        for dll_group in REQUIRED_CUDA_DLL_GROUPS:
            for dll_name in dll_group:
                try:
                    matches = nvidia_root.rglob(dll_name)
                    for dll_path in matches:
                        parent = dll_path.resolve(strict=True).parent
                        key = os.path.normcase(str(parent))
                        if key not in seen:
                            seen.add(key)
                            candidates.append(parent)
                except (OSError, RuntimeError):
                    continue

    return candidates


def _runtime_family(directory: Path) -> Path:
    """Group pip NVIDIA subpackages without mixing independent CUDA installations."""

    parts = directory.parts
    for index, part in enumerate(parts):
        if part.casefold() == "nvidia":
            return Path(*parts[: index + 1])
    return directory


def discover_cuda_runtime(
    candidate_dirs: list[Path] | None = None,
) -> tuple[CudaRuntime | None, str]:
    """Discover a complete runtime without changing PATH or loading DLLs."""

    candidates = _candidate_cuda_dirs() if candidate_dirs is None else candidate_dirs
    families: dict[str, list[Path]] = {}
    family_paths: dict[str, Path] = {}
    for candidate in candidates:
        resolved = _canonical_directory(Path(candidate))
        if resolved is None:
            continue
        family = _runtime_family(resolved)
        key = os.path.normcase(str(family))
        family_paths[key] = family
        families.setdefault(key, []).append(resolved)

    best_missing = [" oder ".join(group) for group in REQUIRED_CUDA_DLL_GROUPS]
    for key, directories in families.items():
        selected: list[Path] = []
        missing: list[str] = []
        for dll_group in REQUIRED_CUDA_DLL_GROUPS:
            match: Path | None = None
            for dll_name in dll_group:
                for directory in directories:
                    candidate = directory / dll_name
                    try:
                        if candidate.is_file():
                            match = candidate.resolve(strict=True)
                            break
                    except (OSError, RuntimeError):
                        continue
                if match is not None:
                    break
            if match is None:
                missing.append(" oder ".join(dll_group))
            else:
                selected.append(match)

        if not missing:
            runtime_dirs = tuple(dict.fromkeys(path.parent for path in selected))
            runtime = CudaRuntime(runtime_dirs, tuple(selected))
            locations = ", ".join(str(path) for path in runtime_dirs)
            return runtime, f"CUDA-Laufzeit-DLLs gefunden in: {locations}"
        if len(missing) < len(best_missing):
            best_missing = missing

    return (
        None,
        "Fehlt: "
        + ", ".join(best_missing)
        + ". Fuer eine einfache lokale Installation starten Sie install_gpu_runtime_windows.ps1 oder nutzen Sie CPU.",
    )


def _activate_cuda_runtime_dirs(found_dirs: set[Path]) -> None:
    """Activate canonical directories once. Kept as a compatible low-level helper."""

    resolved_dirs = [resolved for path in found_dirs if (resolved := _canonical_directory(path))]
    with _GPU_LOCK:
        current_path_parts = [part for part in os.environ.get("PATH", "").split(os.pathsep) if part]
        current_lower = {os.path.normcase(str(Path(part))) for part in current_path_parts}
        prepend_dirs = [
            str(path) for path in sorted(resolved_dirs) if os.path.normcase(str(path)) not in current_lower
        ]
        if prepend_dirs:
            os.environ["PATH"] = os.pathsep.join(prepend_dirs + current_path_parts)

        if hasattr(os, "add_dll_directory"):
            for found_dir in sorted(resolved_dirs):
                if found_dir in _DLL_DIRECTORY_HANDLES:
                    continue
                try:
                    _DLL_DIRECTORY_HANDLES[found_dir] = os.add_dll_directory(str(found_dir))
                except OSError:
                    continue


def _verify_cuda_dlls_loadable(dll_paths: list[Path] | tuple[Path, ...]) -> tuple[bool, str]:
    errors: list[str] = []
    with _GPU_LOCK:
        for raw_path in dict.fromkeys(dll_paths):
            try:
                dll_path = raw_path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                errors.append(f"{raw_path}: {exc}")
                continue
            if dll_path in _CUDA_DLL_HANDLES:
                continue
            try:
                # An absolute canonical path prevents Windows from selecting a namesake DLL elsewhere.
                _CUDA_DLL_HANDLES[dll_path] = ctypes.WinDLL(str(dll_path))
            except OSError as exc:
                errors.append(f"{dll_path.name}: {exc}")

    if errors:
        return (
            False,
            "CUDA-DLLs wurden gefunden, konnten aber nicht geladen werden. "
            "Die App nutzt CPU-Fallback. Details: " + " | ".join(errors),
        )
    return True, "CUDA-DLLs sind im aktuellen Prozess ladbar."


def activate_cuda_runtime(runtime: CudaRuntime | None = None) -> tuple[bool, str]:
    """Activate and verify a previously discovered runtime, idempotently and thread-safely."""

    with _GPU_LOCK:
        if runtime is None:
            runtime = _CUDA_RUNTIME_CACHE
        if runtime is None:
            runtime, summary = discover_cuda_runtime()
            if runtime is None:
                return False, summary
        _activate_cuda_runtime_dirs(set(runtime.directories))
        ok, summary = _verify_cuda_dlls_loadable(runtime.dll_paths)
        if not ok:
            return False, summary
        locations = ", ".join(str(path) for path in runtime.directories)
        return True, f"CUDA-Laufzeit-DLLs aktiviert: {locations}"


def configure_cuda_dll_directories() -> tuple[bool, str]:
    """Compatibility wrapper combining explicit discovery and activation."""

    runtime, summary = discover_cuda_runtime()
    if runtime is None:
        return False, summary
    return activate_cuda_runtime(runtime)


def _detect_nvidia_smi() -> tuple[bool, str]:
    if not shutil.which("nvidia-smi"):
        return False, "nvidia-smi wurde nicht gefunden."

    command = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - hardware specific
        return False, f"nvidia-smi konnte nicht ausgefuehrt werden: {exc}"

    if result.returncode != 0:
        return False, result.stderr.strip() or "nvidia-smi meldet einen Fehler."

    lines = (result.stdout or "").strip().splitlines()
    if not lines:
        return False, "nvidia-smi hat keine GPU gemeldet."
    return True, lines[0]


def _detect_ctranslate2_cuda() -> tuple[bool, str]:
    try:
        import ctranslate2
    except (ImportError, OSError) as exc:
        return False, f"CTranslate2 ist nicht importierbar: {exc}"

    try:
        count = ctranslate2.get_cuda_device_count()
    except (RuntimeError, OSError) as exc:  # pragma: no cover - package/hardware specific
        return False, f"CTranslate2 CUDA-Test fehlgeschlagen: {exc}"

    if count and count > 0:
        return True, f"CTranslate2 sieht {count} CUDA-Geraet(e)."
    return False, "CTranslate2 sieht kein CUDA-Geraet."


def detect_gpu_status(*, force_refresh: bool = False) -> GpuStatus:
    """Detect GPU capability once without mutating process DLL search state."""

    global _CUDA_RUNTIME_CACHE, _GPU_STATUS_CACHE
    with _GPU_LOCK:
        if _GPU_STATUS_CACHE is not None and not force_refresh:
            return _GPU_STATUS_CACHE

        nvidia_detected, nvidia_summary = _detect_nvidia_smi()
        runtime, cuda_libs_summary = discover_cuda_runtime()
        _CUDA_RUNTIME_CACHE = runtime
        ct2_cuda, ct2_summary = _detect_ctranslate2_cuda()
        _GPU_STATUS_CACHE = GpuStatus(
            nvidia_detected=nvidia_detected,
            nvidia_summary=nvidia_summary,
            ctranslate2_cuda_available=ct2_cuda,
            ctranslate2_summary=ct2_summary,
            cuda_libraries_available=runtime is not None,
            cuda_libraries_summary=cuda_libs_summary,
        )
        return _GPU_STATUS_CACHE


def _reset_gpu_state_for_tests() -> None:
    """Clear caches and close owned directory handles; intended for isolated tests only."""

    global _CUDA_RUNTIME_CACHE, _GPU_STATUS_CACHE
    with _GPU_LOCK:
        _GPU_STATUS_CACHE = None
        _CUDA_RUNTIME_CACHE = None
        for handle in _DLL_DIRECTORY_HANDLES.values():
            close = getattr(handle, "close", None)
            if close is not None:
                close()
        _DLL_DIRECTORY_HANDLES.clear()
        _CUDA_DLL_HANDLES.clear()
