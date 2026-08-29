from __future__ import annotations

from pathlib import Path

from .base import Transcriber, TranscriptResult, TranscriptSegment, describe_model
from .faster_whisper_backend import FasterWhisperTranscriber

# Fraction of the shorter segment's duration that must be covered by the
# overlap for two segments to be treated as competing for the same speech
# span, rather than sequential. Tunable; not yet validated against real
# Taglish audio - see design/decisions.md.
_OVERLAP_FRACTION = 0.5


def _overlaps(a: TranscriptSegment, b: TranscriptSegment) -> bool:
    intersection = min(a.end, b.end) - max(a.start, b.start)
    shorter = min(a.end - a.start, b.end - b.start)
    return shorter > 0 and intersection / shorter >= _OVERLAP_FRACTION


def _fuse_segments(
    segments_a: list[TranscriptSegment], segments_b: list[TranscriptSegment]
) -> list[TranscriptSegment]:
    """Merge two independent transcriptions of the same audio into one timeline,
    keeping whichever model was more confident (avg_logprob) for each speech span.

    Relies on both source transcriptions sharing VAD settings over the same audio
    (see DualConfidenceTranscriber) so segment boundaries from A and B usually
    correspond closely - overlapping segments are treated as competing for the
    same span, non-overlapping ones as sequential speech and both kept.
    """
    ordered = sorted(segments_a + segments_b, key=lambda s: s.start)
    fused: list[TranscriptSegment] = []
    for segment in ordered:
        if fused and _overlaps(fused[-1], segment):
            if segment.avg_logprob > fused[-1].avg_logprob:
                fused[-1] = segment
        else:
            fused.append(segment)
    return fused


class DualConfidenceTranscriber(Transcriber):
    """Runs two faster-whisper models (e.g. one per language) over the same audio
    and fuses their outputs by picking, per speech span, whichever model was more
    confident - see design/decisions.md ("Dual-model Taglish fusion") for why this
    is segment-level (not word-level) and why avg_logprob (not word probabilities).
    """

    def __init__(
        self,
        model_a: str,
        model_b: str,
        device: str = "auto",
        language_a: str | None = None,
        language_b: str | None = None,
        vad_filter: bool = True,
        compute_type: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        # Both sub-models must share vad_filter/device so their segment
        # boundaries are directly comparable - shared VAD chunking (Silero VAD
        # is language-model-independent) is what makes timestamp-based overlap
        # matching in _fuse_segments meaningful at all.
        self._transcriber_a = FasterWhisperTranscriber(
            model_size_or_path=model_a,
            device=device,
            language=language_a,
            vad_filter=vad_filter,
            compute_type=compute_type,
            local_files_only=local_files_only,
        )
        self._transcriber_b = FasterWhisperTranscriber(
            model_size_or_path=model_b,
            device=device,
            language=language_b,
            vad_filter=vad_filter,
            compute_type=compute_type,
            local_files_only=local_files_only,
        )
        self.model_label = (
            f"faster-whisper-dual ({describe_model(model_a)}+{describe_model(model_b)})"
        )

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        result_a = self._transcriber_a.transcribe(audio_path)
        result_b = self._transcriber_b.transcribe(audio_path)

        return TranscriptResult(
            segments=_fuse_segments(result_a.segments, result_b.segments),
            language=f"{result_a.language}+{result_b.language}",
            duration=max(result_a.duration, result_b.duration),
        )
