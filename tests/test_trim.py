from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from audio_transcript_parser.trim import trim
from audio_transcript_parser.trim.__main__ import main

FIXTURES = Path(__file__).parent / "fixtures"


def _duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def _stream_codecs(path: Path) -> dict[str, str]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "stream=codec_type,codec_name",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return {s["codec_type"]: s["codec_name"] for s in json.loads(result.stdout)["streams"]}


def _make_multi_keyframe_video(path: Path, duration_s: int = 6) -> Path:
    """Create a tiny MP4 with a keyframe every 1s so start-seeking can be verified."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=5:d={duration_s}",
            "-f", "lavfi", "-i", f"anullsrc=r=16000:cl=mono:d={duration_s}",
            "-c:v", "libx264", "-g", "5", "-keyint_min", "5", "-sc_threshold", "0",
            "-c:a", "aac", "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def test_trim_shortens_with_start_and_end_preserving_codecs(tmp_path: Path) -> None:
    source = _make_multi_keyframe_video(tmp_path / "source.mp4", duration_s=6)
    output = tmp_path / "clipped.mp4"

    result = trim(source, output, start="00:02", end="00:05")

    assert result == output
    assert output.is_file()
    assert _stream_codecs(output) == {"video": "h264", "audio": "aac"}
    assert 2.5 <= _duration(output) <= 3.5


def test_trim_end_only_on_fixture(tmp_path: Path) -> None:
    output = tmp_path / "short.mp4"

    trim(FIXTURES / "sample_video.mp4", output, end="00:02")

    assert output.is_file()
    assert _stream_codecs(output) == {"video": "h264", "audio": "aac"}
    assert _duration(output) < _duration(FIXTURES / "sample_video.mp4")


def test_trim_start_only(tmp_path: Path) -> None:
    source = _make_multi_keyframe_video(tmp_path / "source.mp4", duration_s=6)
    output = tmp_path / "tail.mp4"

    trim(source, output, start="00:03")

    assert output.is_file()
    assert 2.5 <= _duration(output) <= 3.5


def test_trim_supports_non_mp4_container(tmp_path: Path) -> None:
    output = tmp_path / "short.mkv"

    trim(FIXTURES / "sample_video_opus.mkv", output, end="00:01")

    assert output.is_file()
    assert _stream_codecs(output) == {"video": "h264", "audio": "opus"}


def test_trim_requires_start_or_end(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="start or end"):
        trim(FIXTURES / "sample_video.mp4", tmp_path / "out.mp4")


def test_trim_refuses_in_place_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "video.mp4"
    source.write_bytes((FIXTURES / "sample_video.mp4").read_bytes())

    with pytest.raises(ValueError, match="differ from input"):
        trim(source, source, end="00:02")


def test_trim_missing_input_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        trim(tmp_path / "does-not-exist.mp4", tmp_path / "out.mp4", end="00:02")


def test_trim_inverted_range_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        trim(FIXTURES / "sample_video.mp4", tmp_path / "out.mp4", start="00:02", end="00:01")


def test_trim_creates_output_parent_directory(tmp_path: Path) -> None:
    output = tmp_path / "nested" / "dir" / "short.mp4"

    trim(FIXTURES / "sample_video.mp4", output, end="00:02")

    assert output.is_file()


def test_trim_cli_default_and_custom_suffix(tmp_path: Path) -> None:
    source = tmp_path / "lecture.mp4"
    source.write_bytes((FIXTURES / "sample_video.mp4").read_bytes())

    assert main([str(source), "--end", "00:02"]) == 0
    assert (tmp_path / "lecture-trimmed.mp4").is_file()

    assert main([str(source), "--end", "00:02", "--suffix=-small"]) == 0
    assert (tmp_path / "lecture-small.mp4").is_file()
