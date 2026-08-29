from __future__ import annotations

from .base import Transcriber
from .dual_confidence_backend import DualConfidenceTranscriber
from .faster_whisper_backend import FasterWhisperTranscriber

_BACKENDS: dict[str, type[Transcriber]] = {
    "faster-whisper": FasterWhisperTranscriber,
    "faster-whisper-dual": DualConfidenceTranscriber,
}


def list_backends() -> list[str]:
    return sorted(_BACKENDS)


def get_backend_class(name: str) -> type[Transcriber]:
    try:
        return _BACKENDS[name]
    except KeyError:
        available = ", ".join(list_backends()) or "none"
        raise ValueError(
            f"unknown transcriber backend {name!r}; available: {available}"
        ) from None


def create_transcriber(name: str, **config) -> Transcriber:
    return get_backend_class(name)(**config)
