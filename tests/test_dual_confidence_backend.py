from __future__ import annotations

from pathlib import Path

import pytest

from audio_transcript_parser.transcription import faster_whisper_backend as fw_backend
from audio_transcript_parser.transcription.base import TranscriptSegment
from audio_transcript_parser.transcription.dual_confidence_backend import (
    DualConfidenceTranscriber,
    _fuse_segments,
)


def _seg(start: float, end: float, text: str, avg_logprob: float = -0.1) -> TranscriptSegment:
    return TranscriptSegment(start=start, end=end, text=text, avg_logprob=avg_logprob)


def test_fuse_prefers_higher_confidence_on_full_overlap() -> None:
    a = [_seg(0.0, 2.0, "mali", avg_logprob=-0.5)]
    b = [_seg(0.0, 2.0, "tama", avg_logprob=-0.1)]

    fused = _fuse_segments(a, b)

    assert [s.text for s in fused] == ["tama"]


def test_fuse_keeps_both_when_sequential() -> None:
    a = [_seg(0.0, 1.0, "hello")]
    b = [_seg(2.0, 3.0, "kumusta")]

    fused = _fuse_segments(a, b)

    assert [s.text for s in fused] == ["hello", "kumusta"]


def test_fuse_treats_small_overlap_as_sequential() -> None:
    # sliver of overlap, below _OVERLAP_FRACTION of the shorter segment - both kept
    a = [_seg(0.0, 1.0, "hello", avg_logprob=-0.9)]
    b = [_seg(0.95, 2.0, "kumusta", avg_logprob=-0.1)]

    fused = _fuse_segments(a, b)

    assert [s.text for s in fused] == ["hello", "kumusta"]


def test_fuse_treats_majority_overlap_as_competing() -> None:
    a = [_seg(0.0, 1.0, "hello", avg_logprob=-0.9)]
    b = [_seg(0.4, 1.4, "kumusta", avg_logprob=-0.1)]

    fused = _fuse_segments(a, b)

    assert [s.text for s in fused] == ["kumusta"]


class _FakeSegment:
    def __init__(self, start: float, end: float, text: str, avg_logprob: float = -0.1) -> None:
        self.start = start
        self.end = end
        self.text = text
        self.avg_logprob = avg_logprob


class _FakeInfo:
    def __init__(self, language: str = "en", duration: float = 5.0) -> None:
        self.language = language
        self.duration = duration


def _make_dual_fake_model_cls(
    segments_by_model: dict[str, list[_FakeSegment]],
    durations_by_model: dict[str, float] | None = None,
):
    durations_by_model = durations_by_model or {}

    class _FakeWhisperModel:
        def __init__(self, model_size_or_path, device, compute_type, local_files_only=False):
            self.model_size_or_path = model_size_or_path

        def transcribe(self, audio_path, language=None, vad_filter=True):
            segments = segments_by_model[self.model_size_or_path]
            duration = durations_by_model.get(self.model_size_or_path, 5.0)
            return iter(segments), _FakeInfo(language=language or "auto", duration=duration)

    return _FakeWhisperModel


def test_transcribe_fuses_across_two_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"fake")

    segments_by_model = {
        "models/en": [_FakeSegment(0.0, 2.0, "mali", avg_logprob=-0.5)],
        "models/tl": [_FakeSegment(0.0, 2.0, "tama", avg_logprob=-0.1)],
    }
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_dual_fake_model_cls(segments_by_model))

    transcriber = DualConfidenceTranscriber(
        model_a="models/en",
        model_b="models/tl",
        device="cpu",
        language_a="en",
        language_b="tl",
    )
    result = transcriber.transcribe(audio_path)

    assert [s.text for s in result.segments] == ["tama"]
    assert result.language == "en+tl"
    assert transcriber.model_label == "faster-whisper-dual (models/en+models/tl)"


def test_model_label_uses_directory_basename(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model_a_dir = tmp_path / "faster-whisper-small"
    model_a_dir.mkdir()
    model_b_dir = tmp_path / "faster-whisper-small-tagalog"
    model_b_dir.mkdir()

    segments_by_model = {
        str(model_a_dir): [_FakeSegment(0.0, 1.0, "x")],
        str(model_b_dir): [_FakeSegment(0.0, 1.0, "y")],
    }
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_dual_fake_model_cls(segments_by_model))

    transcriber = DualConfidenceTranscriber(
        model_a=str(model_a_dir), model_b=str(model_b_dir), device="cpu"
    )

    assert (
        transcriber.model_label
        == "faster-whisper-dual (faster-whisper-small+faster-whisper-small-tagalog)"
    )


def test_transcribe_missing_file_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    segments_by_model = {"models/en": [], "models/tl": []}
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_dual_fake_model_cls(segments_by_model))

    transcriber = DualConfidenceTranscriber(model_a="models/en", model_b="models/tl", device="cpu")

    with pytest.raises(FileNotFoundError):
        transcriber.transcribe(tmp_path / "missing.wav")
