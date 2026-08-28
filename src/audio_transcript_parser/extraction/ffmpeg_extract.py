from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def extract(input_path: Path, output_path: Path) -> Path:
    """Stream-copy the audio track out of a video file - no re-encode. Works
    for any container ffmpeg can demux (mp4, mkv, ...) and any audio codec;
    output is always Matroska audio (.mka), which accepts stream-copy from any
    codec, so the caller never needs to know or care what the source used."""
    if not input_path.is_file():
        raise FileNotFoundError(f"input file not found: {input_path}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("extracting audio from %s to %s", input_path, output_path)

    result = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(input_path), "-vn", "-acodec", "copy", str(output_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}) extracting {input_path}: "
            f"{result.stderr.strip()}"
        )

    logger.info("wrote extracted audio to %s", output_path)
    return output_path
