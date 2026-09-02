from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from audio_transcript_parser.logging_setup import configure_logging

from .ffmpeg_downsample import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_CRF,
    DEFAULT_FPS,
    DEFAULT_MAX_WIDTH,
    DEFAULT_VIDEO_BUFSIZE,
    DEFAULT_VIDEO_MAXRATE,
    downsample,
)

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-encode a video to a much smaller file size (video + audio kept), "
        "tuned for screen-recorded lectures rather than general video."
    )
    parser.add_argument("input_path", type=Path, help="path to the source video")
    parser.add_argument(
        "output_path",
        type=Path,
        nargs="?",
        default=None,
        help="output video path (default: <input_path stem>-small.mp4)",
    )
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--crf", type=int, default=DEFAULT_CRF)
    parser.add_argument("--video-maxrate", default=DEFAULT_VIDEO_MAXRATE)
    parser.add_argument("--video-bufsize", default=DEFAULT_VIDEO_BUFSIZE)
    parser.add_argument("--audio-bitrate", default=DEFAULT_AUDIO_BITRATE)
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug-level logging"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    output_path = args.output_path or args.input_path.with_name(
        f"{args.input_path.stem}-small.mp4"
    )

    try:
        downsample(
            args.input_path,
            output_path,
            max_width=args.max_width,
            fps=args.fps,
            crf=args.crf,
            video_maxrate=args.video_maxrate,
            video_bufsize=args.video_bufsize,
            audio_bitrate=args.audio_bitrate,
        )
    except Exception:
        logger.exception("downsampling failed")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
