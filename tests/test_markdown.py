from __future__ import annotations

from pathlib import Path

from audio_transcript_parser.formatting.markdown import render_markdown
from audio_transcript_parser.transcription.base import TranscriptResult, TranscriptSegment


def test_render_markdown_includes_header_and_segments() -> None:
    result = TranscriptResult(
        segments=[
            TranscriptSegment(start=0.0, end=1.0, text="Hello."),
            TranscriptSegment(start=61.0, end=63.0, text="One minute in."),
        ],
        language="en",
        duration=63.0,
    )

    markdown = render_markdown(result, Path("clip.mp4"), model_label="faster-whisper (small)")

    assert "# Transcript: clip.mp4" in markdown
    assert "**Language**: en" in markdown
    assert "**Model**: faster-whisper (small)" in markdown
    assert "**[00:00:00]** Hello." in markdown
    assert "**[00:01:01]** One minute in." in markdown


def test_render_markdown_handles_no_speech_detected() -> None:
    result = TranscriptResult(segments=[], language=None, duration=12.0)

    markdown = render_markdown(result, Path("silent.mp4"), model_label="faster-whisper (small)")

    assert "*No speech detected.*" in markdown
    assert "**Language**: unknown" in markdown


def test_render_markdown_hour_plus_timestamp() -> None:
    result = TranscriptResult(
        segments=[TranscriptSegment(start=3725.0, end=3730.0, text="Over an hour in.")],
        language="en",
        duration=3730.0,
    )

    markdown = render_markdown(result, Path("long.mp4"), model_label="faster-whisper (small)")

    assert "**[01:02:05]** Over an hour in." in markdown
