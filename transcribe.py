#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import logging
import sys
from pathlib import Path

from audio_transcript_parser.logging_setup import configure_logging
from audio_transcript_parser.pipeline import run_pipeline
from audio_transcript_parser.transcription.base import describe_model
from audio_transcript_parser.transcription.factory import (
    create_transcriber,
    get_backend_class,
    list_backends,
)

logger = logging.getLogger(__name__)

DEFAULT_BACKEND = "faster-whisper"
DEFAULT_MODEL = "small"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe an audio file to Markdown."
    )
    parser.add_argument("audio_path", type=Path, help="path to the audio file to transcribe")
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        choices=list_backends(),
        help=f"transcription backend to use (default: {DEFAULT_BACKEND})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"model size or identifier (default: {DEFAULT_MODEL}), e.g. tiny/small/medium - "
            "downloaded and cached on first use; OR a path to an already-downloaded model "
            "directory (see `make download-model`), which loads with no network access at "
            "all. Silently ignored if the selected --backend doesn't use this concept."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help=(
            "device to run inference on (default: auto - tries cuda, falls back to cpu). "
            "Silently ignored if the selected --backend doesn't use this concept."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output Markdown path (default: <audio_path> with .md extension)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "cache/local-files-only mode where the backend supports it (e.g. faster-whisper: "
            "skip the Hugging Face Hub network check, error instead of downloading if the "
            "model isn't cached). Silently ignored if the selected --backend doesn't use this "
            "concept, and meaningless for a --model that's already a local path."
        ),
    )
    parser.add_argument(
        "--opt",
        action="append",
        metavar="KEY=VALUE",
        default=[],
        help=(
            "backend-specific option, repeatable (e.g. --opt compute_type=int8_float32 "
            "--opt vad_filter=false). Passed straight through to the backend's constructor - "
            "an unknown key raises immediately, unlike the common flags above. Values are "
            "coerced: true/false -> bool, none -> None, else int/float/str."
        ),
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug-level logging"
    )
    return parser.parse_args(argv)


def _coerce_opt_value(raw: str) -> object:
    lowered = raw.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered == "none":
        return None
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            continue
    return raw


def _parse_opts(items: list[str]) -> dict[str, object]:
    opts: dict[str, object] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--opt must be KEY=VALUE, got {item!r}")
        key, _, raw_value = item.partition("=")
        opts[key] = _coerce_opt_value(raw_value)
    return opts


def _accepted_param_names(backend_cls: type) -> set[str] | None:
    """The backend's __init__ param names, or None if it takes **kwargs (accepts anything)."""
    parameters = inspect.signature(backend_cls.__init__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return None
    return set(parameters) - {"self"}


def _build_config(backend_cls: type, args: argparse.Namespace) -> dict[str, object]:
    """Common CLI flags map to conventional constructor kwarg names, but only get
    forwarded if the chosen backend's constructor actually accepts them - so a
    backend with no notion of "device" (say, a cloud API) doesn't blow up just
    because --device has a default. --opt values are never filtered: an unknown
    key there is a real user-facing error (a typo, not a flag that doesn't apply)."""
    common = {
        "model_size_or_path": args.model,
        "device": args.device,
        "local_files_only": args.offline,
    }
    accepted = _accepted_param_names(backend_cls)
    if accepted is not None:
        for key in list(common):
            if key not in accepted:
                logger.debug(
                    "backend %r has no %r parameter; ignoring --%s",
                    args.backend,
                    key,
                    key.replace("_", "-"),
                )
                del common[key]

    config = {**common, **_parse_opts(args.opt)}
    return config


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    output_path = args.output or args.audio_path.with_suffix(".md")

    try:
        backend_cls = get_backend_class(args.backend)
        config = _build_config(backend_cls, args)
        transcriber = create_transcriber(args.backend, **config)
        # A backend can set its own model_label (e.g. DualConfidenceTranscriber,
        # which has no single --model value to describe) - fall back to the
        # generic "<backend> (<model>)" construction otherwise.
        model_label = getattr(transcriber, "model_label", None) or (
            f"{args.backend} ({describe_model(args.model)})"
        )
        run_pipeline(
            args.audio_path,
            transcriber,
            output_path,
            model_label=model_label,
        )
    except Exception:
        logger.exception("transcription failed")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
