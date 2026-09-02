from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# VBV-capped CRF: quality-driven like plain CRF (smaller output on static
# content), but maxrate/bufsize stop it from ever exceeding the target size -
# unlike plain CRF, whose output size is otherwise unpredictable. Defaults
# target ~200MB/hour (360k video + 64k audio =~ 424kbps =~ 191MB/hour),
# tuned for screen-recorded lectures (slides, little motion), not general video.
DEFAULT_MAX_WIDTH = 1280
DEFAULT_FPS = 10
DEFAULT_CRF = 30
DEFAULT_VIDEO_MAXRATE = "360k"
DEFAULT_VIDEO_BUFSIZE = "720k"
DEFAULT_AUDIO_BITRATE = "64k"


def downsample(
    input_path: Path,
    output_path: Path,
    *,
    max_width: int = DEFAULT_MAX_WIDTH,
    fps: int = DEFAULT_FPS,
    crf: int = DEFAULT_CRF,
    video_maxrate: str = DEFAULT_VIDEO_MAXRATE,
    video_bufsize: str = DEFAULT_VIDEO_BUFSIZE,
    audio_bitrate: str = DEFAULT_AUDIO_BITRATE,
) -> Path:
    """Re-encode a video to a much smaller file size, capping video bitrate
    and downscaling resolution/frame rate. Unlike extraction, this DOES
    re-encode - it's a lossy size reduction for storage/transfer, not a
    lossless stream copy. Keeps both video and audio tracks (unlike
    extraction, which drops video)."""
    if not input_path.is_file():
        raise FileNotFoundError(f"input file not found: {input_path}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downsampling %s to %s", input_path, output_path)

    result = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(input_path),
            "-vf", f"scale='min({max_width},iw)':-2", "-r", str(fps),
            "-c:v", "libx264", "-preset", "medium",
            "-crf", str(crf), "-maxrate", video_maxrate, "-bufsize", video_bufsize,
            "-c:a", "aac", "-b:a", audio_bitrate, "-ac", "1",
            str(output_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}) downsampling {input_path}: "
            f"{result.stderr.strip()}"
        )

    logger.info("wrote downsampled video to %s", output_path)
    return output_path
