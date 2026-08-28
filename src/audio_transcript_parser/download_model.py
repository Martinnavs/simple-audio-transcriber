#!/usr/bin/env python3
"""Pre-download a faster-whisper model into a local directory.

The resulting directory can be pointed at directly via `transcribe.py --model
<dir>` (or `FasterWhisperTranscriber(model_size_or_path=<dir>)`), which loads
straight from disk with zero Hugging Face Hub network calls - regardless of
--offline. Intended for uploading as its own Kaggle Dataset so a Kaggle
session never has to re-download model weights.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from faster_whisper.utils import download_model

from .logging_setup import configure_logging

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_size", help="model size to download, e.g. tiny, small, medium, large-v3"
    )
    parser.add_argument("output_dir", type=Path, help="directory to save the model files into")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug-level logging"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("downloading faster-whisper %r to %s", args.model_size, args.output_dir)
    path = download_model(args.model_size, output_dir=str(args.output_dir))
    logger.info("done: %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
