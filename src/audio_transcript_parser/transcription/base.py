from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


def describe_model(model_size_or_path: str) -> str:
    """Pretty-print a model size ('small') or a local directory path (its basename)
    for display purposes (CLI model_label construction). Shared so a directory path
    doesn't dump its full length into a transcript header or CLI-built label."""
    return Path(model_size_or_path).name if Path(model_size_or_path).is_dir() else model_size_or_path


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    # -inf, not 0.0: avg_logprob is always <= 0 in real usage, so 0.0 would
    # look like *perfect* confidence for a segment that never set this and
    # would wrongly win any confidence comparison against a real value.
    avg_logprob: float = float("-inf")


@dataclass(frozen=True)
class TranscriptResult:
    segments: list[TranscriptSegment]
    language: str | None
    duration: float


class Transcriber(ABC):
    """Backend-agnostic contract for turning an audio file into a TranscriptResult.

    Backend configuration (model size, device, language, ...) is supplied at
    construction time via the concrete implementation's __init__, not here -
    transcribe() only ever needs the audio path so callers stay decoupled
    from any one backend's config shape.
    """

    @abstractmethod
    def transcribe(self, audio_path: Path) -> TranscriptResult:
        raise NotImplementedError
