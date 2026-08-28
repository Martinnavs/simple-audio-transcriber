from __future__ import annotations

from pathlib import Path

import pytest

import transcribe
from audio_transcript_parser.transcription.base import Transcriber, TranscriptResult
from audio_transcript_parser.transcription.factory import _BACKENDS


class _FullConfigBackend(Transcriber):
    """Accepts every common CLI concept - the happy path (faster-whisper today)."""

    def __init__(self, model_size_or_path="small", device="auto", local_files_only=False):
        self.model_size_or_path = model_size_or_path
        self.device = device
        self.local_files_only = local_files_only

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        return TranscriptResult(segments=[], language=None, duration=0.0)


class _MinimalBackend(Transcriber):
    """Only understands a model identifier - e.g. a hypothetical cloud API backend
    with no local device/cache concept at all."""

    def __init__(self, model_size_or_path="default"):
        self.model_size_or_path = model_size_or_path

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        return TranscriptResult(segments=[], language=None, duration=0.0)


@pytest.fixture(autouse=True)
def registered_test_backends(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(_BACKENDS, "full-config", _FullConfigBackend)
    monkeypatch.setitem(_BACKENDS, "minimal", _MinimalBackend)


def test_build_config_forwards_all_common_flags_to_a_backend_that_accepts_them() -> None:
    args = transcribe.parse_args(
        ["--backend", "full-config", "--model", "small", "--device", "cpu", "--offline", "x.wav"]
    )

    config = transcribe._build_config(_FullConfigBackend, args)

    assert config == {
        "model_size_or_path": "small",
        "device": "cpu",
        "local_files_only": True,
    }


def test_build_config_silently_drops_unsupported_common_flags() -> None:
    args = transcribe.parse_args(
        ["--backend", "minimal", "--model", "some-model", "--device", "cuda", "x.wav"]
    )

    config = transcribe._build_config(_MinimalBackend, args)

    assert config == {"model_size_or_path": "some-model"}


def test_build_config_merges_opt_overrides() -> None:
    args = transcribe.parse_args(
        ["--backend", "full-config", "--opt", "device=cuda", "x.wav"]
    )

    config = transcribe._build_config(_FullConfigBackend, args)

    # --opt overrides the --device default since it's applied after the common flags
    assert config["device"] == "cuda"


def test_parse_opts_coerces_types() -> None:
    opts = transcribe._parse_opts(
        ["vad_filter=false", "beam_size=5", "temperature=0.2", "language=none", "name=en"]
    )

    assert opts == {
        "vad_filter": False,
        "beam_size": 5,
        "temperature": 0.2,
        "language": None,
        "name": "en",
    }


def test_parse_opts_rejects_malformed_entry() -> None:
    with pytest.raises(ValueError, match="KEY=VALUE"):
        transcribe._parse_opts(["not-a-key-value-pair"])


def test_main_dispatches_to_selected_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []

    class _RecordingBackend(_MinimalBackend):
        def transcribe(self, audio_path: Path) -> TranscriptResult:
            calls.append(audio_path)
            return TranscriptResult(segments=[], language="en", duration=1.0)

    monkeypatch.setitem(_BACKENDS, "minimal", _RecordingBackend)

    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"fake")
    output_path = tmp_path / "out.md"

    exit_code = transcribe.main(
        ["--backend", "minimal", "--model", "x", "--output", str(output_path), str(audio_path)]
    )

    assert exit_code == 0
    assert calls == [audio_path]
    assert "minimal (x)" in output_path.read_text()


def test_main_unknown_backend_exits_nonzero() -> None:
    with pytest.raises(SystemExit):
        transcribe.parse_args(["--backend", "not-registered", "x.wav"])
