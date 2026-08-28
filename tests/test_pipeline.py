from __future__ import annotations

from pathlib import Path

import pytest

from audio_transcript_parser.pipeline import run_pipeline
from audio_transcript_parser.transcription.base import TranscriptResult


def test_run_pipeline_writes_markdown(fake_transcriber, sample_audio: Path, tmp_path: Path) -> None:
    output_path = tmp_path / "out.md"

    result_path = run_pipeline(
        sample_audio, fake_transcriber, output_path, model_label="faster-whisper (small)"
    )

    assert result_path == output_path
    assert output_path.is_file()
    content = output_path.read_text()
    assert "Hello there." in content
    assert fake_transcriber.calls == [sample_audio]


def test_run_pipeline_creates_missing_output_dir(fake_transcriber, sample_audio: Path, tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "dir" / "out.md"

    run_pipeline(sample_audio, fake_transcriber, output_path, model_label="faster-whisper (small)")

    assert output_path.is_file()


def test_run_pipeline_missing_audio_raises(fake_transcriber, tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.wav"

    with pytest.raises(FileNotFoundError):
        run_pipeline(missing, fake_transcriber, tmp_path / "out.md", model_label="faster-whisper (small)")

    assert fake_transcriber.calls == []


def test_run_pipeline_logs_warning_on_no_speech(fake_transcriber, sample_audio: Path, tmp_path: Path, caplog) -> None:
    fake_transcriber.result = TranscriptResult(segments=[], language=None, duration=4.0)

    with caplog.at_level("WARNING"):
        run_pipeline(sample_audio, fake_transcriber, tmp_path / "out.md", model_label="faster-whisper (small)")

    assert any("no speech detected" in record.message for record in caplog.records)
