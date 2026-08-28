from __future__ import annotations

from pathlib import Path

import pytest

from audio_transcript_parser.transcription.factory import create_transcriber

FIXTURE = Path(__file__).parent / "fixtures" / "sample_short.wav"


@pytest.mark.slow
def test_real_transcription_produces_expected_words() -> None:
    transcriber = create_transcriber(
        "faster-whisper", model_size_or_path="tiny", device="cpu", language="en"
    )

    result = transcriber.transcribe(FIXTURE)

    assert result.segments
    full_text = " ".join(segment.text for segment in result.segments).lower()
    assert "quick" in full_text
    assert "fox" in full_text
    assert result.language == "en"
    assert result.duration == pytest.approx(3.3, abs=0.5)
