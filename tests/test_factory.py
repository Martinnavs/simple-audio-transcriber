from __future__ import annotations

import pytest

from audio_transcript_parser.transcription.base import Transcriber, TranscriptResult
from audio_transcript_parser.transcription.factory import _BACKENDS, create_transcriber


class _DummyTranscriber(Transcriber):
    def __init__(self, **config) -> None:
        self.config = config

    def transcribe(self, audio_path):  # pragma: no cover - not exercised here
        return TranscriptResult(segments=[], language=None, duration=0.0)


def test_create_transcriber_unknown_backend_raises() -> None:
    with pytest.raises(ValueError, match="unknown transcriber backend"):
        create_transcriber("not-a-real-backend")


def test_create_transcriber_passes_config_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_BACKENDS, "dummy", _DummyTranscriber)

    transcriber = create_transcriber("dummy", model_size="tiny", device="cpu")

    assert isinstance(transcriber, _DummyTranscriber)
    assert transcriber.config == {"model_size": "tiny", "device": "cpu"}
