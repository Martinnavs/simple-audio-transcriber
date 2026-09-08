#!/usr/bin/env python3
"""video -> audio -> transcript, chained locally.

Convenience for the CPU-only / local dev path (spec.md §8.1) - the primary
workflow still splits extraction (WSL) from transcription (Kaggle) across
machines (spec.md §3), so use `make extract` + `transcribe.py` separately
when that split actually matters (i.e. real GPU runs). This script doesn't
modify either stage - it just calls extraction.extract() and transcribe.py's
own config-building helpers in sequence, so each part stays independently
usable and testable.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import transcribe
from audio_transcript_parser.extraction import extract
from audio_transcript_parser.logging_setup import configure_logging
from audio_transcript_parser.pipeline import run_pipeline
from audio_transcript_parser.transcription.base import describe_model
from audio_transcript_parser.transcription.factory import (
    create_transcriber,
    get_backend_class,
    list_backends,
)

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract audio from a video and transcribe it to Markdown, chained locally."
    )
    parser.add_argument("video_path", type=Path, help="path to the source video (mp4, mkv, ...)")
    parser.add_argument(
        "--audio-output",
        type=Path,
        default=None,
        help="path for the extracted audio (default: <video_path> with a .mka extension)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output Markdown path (default: <video_path> with a .md extension)",
    )
    parser.add_argument(
        "--backend",
        default=transcribe.DEFAULT_BACKEND,
        choices=list_backends(),
        help=f"transcription backend to use (default: {transcribe.DEFAULT_BACKEND})",
    )
    parser.add_argument(
        "--model",
        default=transcribe.DEFAULT_MODEL,
        help=f"model size or identifier (default: {transcribe.DEFAULT_MODEL}); see transcribe.py --help",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="device to run inference on (default: auto - tries cuda, falls back to cpu)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="cache/local-files-only mode where the backend supports it",
    )
    parser.add_argument(
        "--opt",
        action="append",
        metavar="KEY=VALUE",
        default=[],
        help="backend-specific option, repeatable; see transcribe.py --help",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug-level logging"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    audio_path = args.audio_output or args.video_path.with_suffix(".mka")
    output_path = args.output or args.video_path.with_suffix(".md")

    if audio_path == args.video_path:
        logger.error(
            "refusing to extract %s into itself (default audio output matches the input "
            "path because it's already .mka) - pass --audio-output to pick a different "
            "path, or if %s is already audio-only, run transcribe.py directly instead",
            args.video_path,
            args.video_path,
        )
        return 1

    try:
        extract(args.video_path, audio_path)

        backend_cls = get_backend_class(args.backend)
        config = transcribe._build_config(backend_cls, args)
        transcriber = create_transcriber(args.backend, **config)
        model_label = getattr(transcriber, "model_label", None) or (
            f"{args.backend} ({describe_model(args.model)})"
        )
        run_pipeline(
            audio_path,
            transcriber,
            output_path,
            model_label=model_label,
        )
    except Exception:
        logger.exception("video-to-transcript failed")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
