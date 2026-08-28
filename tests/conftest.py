from __future__ import annotations

from pathlib import Path

import pytest

from audio_transcript_parser.transcription.base import (
    Transcriber,
    TranscriptResult,
    TranscriptSegment,
)


class FakeTranscriber(Transcriber):
    """A Transcriber stub for tests that don't need real inference."""

    def __init__(self, result: TranscriptResult | None = None) -> None:
        self.result = result or TranscriptResult(
            segments=[
                TranscriptSegment(start=0.0, end=2.5, text="Hello there."),
                TranscriptSegment(start=2.5, end=5.0, text="This is a test."),
            ],
            language="en",
            duration=5.0,
        )
        self.calls: list[Path] = []

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        self.calls.append(audio_path)
        return self.result


@pytest.fixture
def fake_transcriber() -> FakeTranscriber:
    return FakeTranscriber()


@pytest.fixture
def sample_audio(tmp_path: Path) -> Path:
    path = tmp_path / "sample.wav"
    path.write_bytes(b"not real audio, just needs to exist")
    return path
