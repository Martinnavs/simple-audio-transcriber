from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from audio_transcript_parser.logging_setup import configure_logging

from .ffmpeg_trim import DEFAULT_SUFFIX, trim

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trim a video or audio file to a timestamp range via stream copy (no re-encode)."
    )
    parser.add_argument("input_path", type=Path, help="path to the source media file")
    parser.add_argument(
        "output_path",
        type=Path,
        nargs="?",
        default=None,
        help=f"output path (default: <input_path stem>{DEFAULT_SUFFIX}<ext>)",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="start timestamp in the source file (e.g. 27:00, 00:27:00, 1620)",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="end timestamp in the source file (e.g. 1:30:00, 01:30:00, 5400)",
    )
    parser.add_argument(
        "--suffix",
        default=DEFAULT_SUFFIX,
        help=(
            f"suffix appended to input stem when output_path is omitted "
            f"(default: {DEFAULT_SUFFIX}; use --suffix=-foo for leading dashes)"
        ),
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug-level logging"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    output_path = args.output_path or args.input_path.with_name(
        f"{args.input_path.stem}{args.suffix}{args.input_path.suffix}"
    )

    try:
        trim(args.input_path, output_path, start=args.start, end=args.end)
    except Exception:
        logger.exception("trimming failed")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
