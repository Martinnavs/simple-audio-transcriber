from __future__ import annotations

from pathlib import Path

import pytest

from audio_transcript_parser.transcription import faster_whisper_backend as fw_backend
from audio_transcript_parser.transcription.faster_whisper_backend import FasterWhisperTranscriber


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


def _make_fake_model_cls(fail_on: frozenset[str] = frozenset()):
    class _FakeWhisperModel:
        def __init__(self, model_size_or_path, device, compute_type, local_files_only=False):
            if device in fail_on:
                raise RuntimeError(f"fake failure for device={device}")
            self.model_size_or_path = model_size_or_path
            self.device = device
            self.compute_type = compute_type
            self.local_files_only = local_files_only

        def transcribe(self, audio_path, language=None, vad_filter=True):
            segments = [_FakeSegment(0.0, 1.0, " hi "), _FakeSegment(1.0, 2.5, "there")]
            return iter(segments), _FakeInfo()

    return _FakeWhisperModel


def test_auto_device_falls_back_to_cpu_on_cuda_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls(fail_on=frozenset({"cuda"})))

    transcriber = FasterWhisperTranscriber(model_size_or_path="tiny", device="auto")

    assert transcriber.device_used == "cpu"
    assert transcriber.compute_type_used == "int8"


def test_auto_device_uses_cuda_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls())

    transcriber = FasterWhisperTranscriber(model_size_or_path="tiny", device="auto")

    assert transcriber.device_used == "cuda"
    assert transcriber.compute_type_used == "float16"


def test_explicit_cpu_device_uses_int8_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls())

    transcriber = FasterWhisperTranscriber(model_size_or_path="tiny", device="cpu")

    assert transcriber.device_used == "cpu"
    assert transcriber.compute_type_used == "int8"


def test_explicit_device_does_not_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls(fail_on=frozenset({"cuda"})))

    with pytest.raises(RuntimeError, match="fake failure"):
        FasterWhisperTranscriber(model_size_or_path="tiny", device="cuda")


def test_compute_type_override_is_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls())

    transcriber = FasterWhisperTranscriber(model_size_or_path="tiny", device="cpu", compute_type="int8_float32")

    assert transcriber.compute_type_used == "int8_float32"


def test_transcribe_maps_segments_and_strips_text(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls())
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"fake")

    transcriber = FasterWhisperTranscriber(model_size_or_path="tiny", device="cpu")
    result = transcriber.transcribe(audio_path)

    assert [s.text for s in result.segments] == ["hi", "there"]
    assert [s.avg_logprob for s in result.segments] == [-0.1, -0.1]
    assert result.language == "en"
    assert result.duration == 5.0


def test_transcribe_missing_file_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls())
    transcriber = FasterWhisperTranscriber(model_size_or_path="tiny", device="cpu")

    with pytest.raises(FileNotFoundError):
        transcriber.transcribe(tmp_path / "missing.wav")


def test_local_files_only_defaults_to_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls())

    transcriber = FasterWhisperTranscriber(model_size_or_path="tiny", device="cpu")

    assert transcriber._model.local_files_only is False


def test_local_files_only_true_is_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls())

    transcriber = FasterWhisperTranscriber(
        model_size_or_path="tiny", device="cpu", local_files_only=True
    )

    assert transcriber._model.local_files_only is True


def test_local_files_only_passed_through_on_auto_cuda_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        fw_backend, "WhisperModel", _make_fake_model_cls(fail_on=frozenset({"cuda"}))
    )

    transcriber = FasterWhisperTranscriber(
        model_size_or_path="tiny", device="auto", local_files_only=True
    )

    assert transcriber.device_used == "cpu"
    assert transcriber._model.local_files_only is True


def test_model_size_or_path_accepts_a_local_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # We don't re-implement faster-whisper's own os.path.isdir(...) branching here -
    # this just confirms our wrapper forwards a directory path through unchanged,
    # which is all faster-whisper needs to skip the Hugging Face Hub entirely.
    monkeypatch.setattr(fw_backend, "WhisperModel", _make_fake_model_cls())
    model_dir = tmp_path / "faster-whisper-tiny"
    model_dir.mkdir()

    transcriber = FasterWhisperTranscriber(model_size_or_path=str(model_dir), device="cpu")

    assert transcriber._model.model_size_or_path == str(model_dir)
