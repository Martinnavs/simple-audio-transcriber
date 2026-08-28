# simple-audio-transcriber

Vibe-coded audio transcriber: takes in a video (anything `ffmpeg` can demux — MP4, MKV, ...) and
outputs a timestamped Markdown transcript of its spoken audio. Transcription backends are
swappable through a common `Transcriber` interface (`faster-whisper` is the only one implemented
today), and the two stages — video→audio and audio→transcript — are built to run independently as
well as chained end-to-end.

## Why it's split into two stages

Real transcription needs a GPU to be fast, but the dev machine's GPU (a Maxwell-class card) can't
do CUDA inside WSL2 — a hard, confirmed platform limitation, not a driver issue. So:

- **Extraction** (pulling the audio track out of a video) runs locally, on CPU, near-instantly —
  it's just an `ffmpeg` stream-copy, no re-encode.
- **Transcription** (the actual GPU-bound work) is meant to run on **Kaggle's free GPU
  notebooks**, with the two stages handed off across machines via a single small audio file.

See [`design/spec.md`](design/spec.md) for the full architecture and
[`design/decisions.md`](design/decisions.md) for the reasoning and alternatives considered behind
every non-obvious choice — most of it is evidence-based (empirically verified against the running
system), not assumed.

## Quick start

```bash
uv sync                              # installs deps into .venv (Python 3.12, pinned - see .python-version)

# Stage 1: extract audio from a video (any ffmpeg-readable container)
make extract INPUT=lecture.mp4       # -> lecture.mka

# Stage 2: transcribe an audio file to Markdown
uv run python transcribe.py lecture.mka --model small --device auto

# Or both, chained, for local/CPU dev (see caveat below)
uv run python video_to_transcript.py lecture.mp4 --model tiny --device cpu
```

`video_to_transcript.py` is a local convenience that runs both stages back-to-back on one
machine — it does **not** replace the Kaggle handoff. For real GPU-speed transcription, run
extraction locally and transcription on Kaggle as two separate steps; see
[`design/kaggle-workflow.md`](design/kaggle-workflow.md) for the full walkthrough (uploading
datasets, notebook setup, troubleshooting).

No video/MP4 on hand? Try the audio-only demo instead:

```bash
make demo TEXT="whatever you want it to say"
```

## Features

- **Format-agnostic extraction** — no per-container branching; any video `ffmpeg` can demux
  works, output is always `.mka` (Matroska audio) regardless of source codec.
- **Backend-agnostic transcription CLI** — `--backend` dispatches through a factory; adding a new
  transcription engine doesn't require touching the CLI, extraction, or formatting code. See
  [`design/adding-a-backend.md`](design/adding-a-backend.md).
- **Fail loud, not silent** — missing `ffmpeg`, unreadable audio, unrecoverable transcription
  errors all raise and exit non-zero. The one deliberate exception is `--device auto`'s
  cuda→cpu fallback on model load.
- **Offline-friendly model loading** — `--model` accepts a local directory (via
  `make download-model`), which never touches the network — the actual fix for Kaggle
  re-downloading model weights every fresh session.

## Development

```bash
uv run pytest              # fast, mocked - no model weights, no network (~0.1s)
uv run pytest -m slow      # + a real end-to-end run against faster-whisper (tiny model, CPU)
```

Tests for extraction run real `ffmpeg` against tiny synthetic fixtures in `tests/fixtures/`
(`espeak-ng`-generated speech, committed rather than generated at test time).

## Design docs

- [`design/spec.md`](design/spec.md) — what's built and how.
- [`design/decisions.md`](design/decisions.md) — why, alternatives considered, evidence.
- [`design/adding-a-backend.md`](design/adding-a-backend.md) — steps + a worked example for
  registering a second transcription backend.
- [`design/kaggle-workflow.md`](design/kaggle-workflow.md) — step-by-step Kaggle runbook.

## Status

Personal-use tool, not a product. See `CLAUDE.md`'s "Known gaps" for what's deliberately not
built yet (batch/directory input, a `--language` flag, lossless-source re-encoding, ...).
