from __future__ import annotations

from datetime import datetime
from math import isfinite
from pathlib import Path


def format_timestamp(seconds: float) -> str:
    seconds = float(seconds)
    if not isfinite(seconds):
        raise ValueError("Timestamp seconds must be finite.")
    seconds = max(0.0, seconds)
    total_ms = int(round(seconds * 1000))
    total_seconds, millis = divmod(total_ms, 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if millis:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def build_unique_output_path(
    video_path: Path,
    output_dir: Path,
    *,
    timestamp: datetime | None = None,
) -> Path:
    output_dir = Path(output_dir)
    stem = Path(video_path).stem
    base = output_dir / f"{stem}_transcript.txt"
    if not base.exists():
        return base

    stamp = (timestamp or datetime.now()).strftime("%Y%m%d_%H%M%S")
    stamped = output_dir / f"{stem}_transcript_{stamp}.txt"
    if not stamped.exists():
        return stamped

    counter = 2
    while True:
        candidate = output_dir / f"{stem}_transcript_{stamp}_{counter}.txt"
        if not candidate.exists():
            return candidate
        counter += 1
