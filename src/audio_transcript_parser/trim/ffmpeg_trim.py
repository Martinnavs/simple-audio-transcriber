from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_SUFFIX = "-trimmed"
_FASTSTART_EXTENSIONS = {".mp4", ".m4v", ".mov", ".m4a"}


def trim(
    input_path: Path,
    output_path: Path,
    *,
    start: str | None = None,
    end: str | None = None,
) -> Path:
    """Trim a media file to [start, end] via ffmpeg stream copy (no re-encode).

    Works for any container ffmpeg can demux/mux (mp4, mkv, mka, ...). Because
    it stream-copies rather than re-encoding, seeking to `start` snaps to the
    nearest preceding keyframe (MP4 uses an edit list to hide the pre-roll)."""
    if not start and not end:
        raise ValueError("at least one of start or end must be specified")
    if not input_path.is_file():
        raise FileNotFoundError(f"input file not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError(f"output path must differ from input path: {output_path}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        "trimming %s (%s..%s) to %s", input_path, start or "", end or "", output_path
    )

    # -ss and -to before -i both refer to source timestamps (ffmpeg >= 4.0);
    # placing -to after -i would interpret it as output duration instead.
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start:
        cmd.extend(["-ss", start])
    if end:
        cmd.extend(["-to", end])
    cmd.extend(["-i", str(input_path), "-c", "copy"])
    if output_path.suffix.lower() in _FASTSTART_EXTENSIONS:
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(str(output_path))

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}) trimming {input_path}: "
            f"{result.stderr.strip()}"
        )

    logger.info("wrote trimmed media to %s", output_path)
    return output_path
