from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from audio_transcript_parser.extraction import extract

FIXTURES = Path(__file__).parent / "fixtures"


def _audio_codec(path: Path) -> str:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_name",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)["streams"][0]["codec_name"]


@pytest.mark.parametrize(
    ("source_name", "expected_codec"),
    [
        ("sample_video.mp4", "aac"),
        ("sample_video_opus.mkv", "opus"),
    ],
)
def test_extract_stream_copies_audio_regardless_of_source_format(
    source_name: str, expected_codec: str, tmp_path: Path
) -> None:
    output_path = tmp_path / "audio.mka"

    result = extract(FIXTURES / source_name, output_path)

    assert result == output_path
    assert output_path.is_file()
    assert _audio_codec(output_path) == expected_codec


def test_extract_missing_input_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract(tmp_path / "does-not-exist.mp4", tmp_path / "out.mka")


def test_extract_no_audio_stream_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        extract(FIXTURES / "sample_video_noaudio.mp4", tmp_path / "out.mka")


def test_extract_creates_output_parent_directory(tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "dir" / "audio.mka"

    extract(FIXTURES / "sample_video.mp4", output_path)

    assert output_path.is_file()
