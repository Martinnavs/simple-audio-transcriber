from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from ..transcription.base import TranscriptResult


def _format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def render_markdown(result: TranscriptResult, source_path: Path, model_label: str) -> str:
    processed = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    lines = [
        f"# Transcript: {source_path.name}",
        "",
        f"- **Source**: {source_path.name}",
        f"- **Duration**: {_format_timestamp(result.duration)}",
        f"- **Language**: {result.language or 'unknown'}",
        f"- **Model**: {model_label}",
        f"- **Processed**: {processed}",
        "",
        "---",
        "",
    ]

    if not result.segments:
        lines.append("*No speech detected.*")
    else:
        for segment in result.segments:
            lines.append(f"**[{_format_timestamp(segment.start)}]** {segment.text}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
