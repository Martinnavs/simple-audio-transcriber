from __future__ import annotations

import logging
from pathlib import Path

from faster_whisper import WhisperModel

from .base import Transcriber, TranscriptResult, TranscriptSegment

logger = logging.getLogger(__name__)

_CUDA_COMPUTE_TYPE = "float16"
_CPU_COMPUTE_TYPE = "int8"


class FasterWhisperTranscriber(Transcriber):
    def __init__(
        self,
        model_size_or_path: str = "small",
        device: str = "auto",
        compute_type: str | None = None,
        language: str | None = None,
        vad_filter: bool = True,
        local_files_only: bool = False,
    ) -> None:
        """model_size_or_path: a preset size (e.g. "small", downloaded from the
        Hugging Face Hub on first use and cached), or a filesystem path to an
        already-downloaded CTranslate2 model directory (see
        `audio_transcript_parser.download_model`) - the latter never touches
        the network, regardless of local_files_only.

        local_files_only: only meaningful when model_size_or_path is a preset
        size. If True, refuses to hit the network and only uses what's
        already in the Hugging Face cache, raising if nothing is cached for
        that model yet. Ignored (there's no network involved either way) when
        model_size_or_path is already a local directory.
        """
        self._language = language
        self._vad_filter = vad_filter
        self._model, self.device_used, self.compute_type_used = self._load_model(
            model_size_or_path, device, compute_type, local_files_only
        )

    @staticmethod
    def _load_model(
        model_size_or_path: str, device: str, compute_type: str | None, local_files_only: bool
    ) -> tuple[WhisperModel, str, str]:
        if device == "auto":
            resolved = compute_type or _CUDA_COMPUTE_TYPE
            try:
                logger.info(
                    "loading faster-whisper %r on cuda (compute_type=%s)",
                    model_size_or_path,
                    resolved,
                )
                model = WhisperModel(
                    model_size_or_path,
                    device="cuda",
                    compute_type=resolved,
                    local_files_only=local_files_only,
                )
                return model, "cuda", resolved
            except Exception as exc:  # CUDA absent/unusable - fall back to CPU
                logger.warning(
                    "CUDA unavailable for faster-whisper (%s); falling back to CPU", exc
                )
                resolved = compute_type or _CPU_COMPUTE_TYPE
                model = WhisperModel(
                    model_size_or_path,
                    device="cpu",
                    compute_type=resolved,
                    local_files_only=local_files_only,
                )
                return model, "cpu", resolved

        resolved = compute_type or (
            _CUDA_COMPUTE_TYPE if device == "cuda" else _CPU_COMPUTE_TYPE
        )
        logger.info(
            "loading faster-whisper %r on %s (compute_type=%s)",
            model_size_or_path,
            device,
            resolved,
        )
        model = WhisperModel(
            model_size_or_path,
            device=device,
            compute_type=resolved,
            local_files_only=local_files_only,
        )
        return model, device, resolved

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        if not audio_path.is_file():
            raise FileNotFoundError(f"audio file not found: {audio_path}")

        segments_iter, info = self._model.transcribe(
            str(audio_path),
            language=self._language,
            vad_filter=self._vad_filter,
        )

        segments = [
            TranscriptSegment(
                start=segment.start,
                end=segment.end,
                text=segment.text.strip(),
                avg_logprob=segment.avg_logprob,
            )
            for segment in segments_iter
        ]

        return TranscriptResult(
            segments=segments,
            language=info.language,
            duration=info.duration,
        )
