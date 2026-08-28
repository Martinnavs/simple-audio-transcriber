from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from audio_transcript_parser.logging_setup import configure_logging

from .ffmpeg_extract import extract

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract the audio track from a video file (any container ffmpeg can demux)."
    )
    parser.add_argument("input_path", type=Path, help="path to the source video (mp4, mkv, ...)")
    parser.add_argument(
        "output_path",
        type=Path,
        nargs="?",
        default=None,
        help="output audio path (default: <input_path> with a .mka extension)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug-level logging"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    output_path = args.output_path or args.input_path.with_suffix(".mka")

    try:
        extract(args.input_path, output_path)
    except Exception:
        logger.exception("extraction failed")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
