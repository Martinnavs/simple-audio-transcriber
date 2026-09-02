from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from audio_transcript_parser.downsample import downsample

FIXTURES = Path(__file__).parent / "fixtures"


def _video_stream(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,codec_name",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)["streams"][0]


def _audio_stream(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,channels",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)["streams"][0]


def test_downsample_scales_width_and_caps_frame_rate(tmp_path: Path) -> None:
    output_path = tmp_path / "small.mp4"

    result = downsample(FIXTURES / "sample_video.mp4", output_path, max_width=32, fps=1)

    assert result == output_path
    assert output_path.is_file()
    video = _video_stream(output_path)
    assert video["width"] == 32
    assert video["r_frame_rate"] == "1/1"


def test_downsample_keeps_both_video_and_audio(tmp_path: Path) -> None:
    output_path = tmp_path / "small.mp4"

    downsample(FIXTURES / "sample_video.mp4", output_path)

    video = _video_stream(output_path)
    audio = _audio_stream(output_path)
    assert video["codec_name"] == "h264"
    assert audio["codec_name"] == "aac"
    assert audio["channels"] == 1


def test_downsample_missing_input_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        downsample(tmp_path / "does-not-exist.mp4", tmp_path / "out.mp4")


def test_downsample_creates_output_parent_directory(tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "dir" / "small.mp4"

    downsample(FIXTURES / "sample_video.mp4", output_path)

    assert output_path.is_file()
