from __future__ import annotations

from pathlib import Path

import video_to_transcript


def test_refuses_to_extract_mka_input_into_itself(tmp_path: Path) -> None:
    video_path = tmp_path / "lecture.mka"
    video_path.write_bytes(b"not a real mka, guard should exit before touching it")

    exit_code = video_to_transcript.main([str(video_path)])

    assert exit_code == 1
    assert video_path.read_bytes() == b"not a real mka, guard should exit before touching it"


def test_audio_output_flag_bypasses_the_guard(tmp_path: Path, monkeypatch) -> None:
    video_path = tmp_path / "lecture.mka"
    video_path.write_bytes(b"input")
    audio_path = tmp_path / "extracted.mka"

    calls = []
    monkeypatch.setattr(
        video_to_transcript, "extract", lambda src, dst: calls.append((src, dst))
    )

    def _fail_pipeline(*args, **kwargs):
        raise RuntimeError("stop after extract - transcription isn't under test here")

    monkeypatch.setattr(video_to_transcript, "run_pipeline", _fail_pipeline)

    exit_code = video_to_transcript.main(
        [str(video_path), "--audio-output", str(audio_path)]
    )

    assert exit_code == 1
    assert calls == [(video_path, audio_path)]
