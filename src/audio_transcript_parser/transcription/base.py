from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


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
