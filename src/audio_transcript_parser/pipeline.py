from __future__ import annotations

import logging
from pathlib import Path

from .formatting.markdown import render_markdown
from .transcription.base import Transcriber

logger = logging.getLogger(__name__)


def run_pipeline(
    audio_path: Path, transcriber: Transcriber, output_path: Path, model_label: str
) -> Path:
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")

    logger.info("transcribing %s", audio_path)
    result = transcriber.transcribe(audio_path)

    if not result.segments:
        logger.warning("no speech detected in %s", audio_path)
    else:
        logger.info(
            "transcribed %d segment(s), duration=%.1fs, language=%s",
            len(result.segments),
            result.duration,
            result.language,
        )

    markdown = render_markdown(result, audio_path, model_label)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")
    logger.info("wrote transcript to %s", output_path)
    return output_path
