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
make sync                            # pyenv install the pinned Python version, then uv sync into .venv

# Optional: shrink or trim a source video before doing anything else
make downsample INPUT=lecture.mp4    # -> lecture-small.mp4, re-encoded (video + audio kept)
make trim INPUT=lecture.mp4 START=27:00 END=1:30:00  # -> lecture-trimmed.mp4, stream-copied

# Stage 1: extract audio from a video (any ffmpeg-readable container)
make extract INPUT=lecture.mp4       # -> lecture.mka

# Stage 2: transcribe an audio file to Markdown
make transcribe AUDIO=lecture.mka MODEL=small DEVICE=auto

# Or both, chained, for local/CPU dev (see caveat below)
make video-to-transcript VIDEO=lecture.mp4 MODEL=tiny DEVICE=cpu
```

`make transcribe`/`video-to-transcript` are thin wrappers around `transcribe.py`/
`video_to_transcript.py` — call the scripts directly if you want flags the Makefile doesn't
forward (`--backend`, `--opt`, ...).

`video_to_transcript.py` is a local convenience that runs both stages back-to-back on one
machine — it does **not** replace the Kaggle handoff. For real GPU-speed transcription, run
extraction locally and transcription on Kaggle as two separate steps; see
[`design/kaggle-workflow.md`](design/kaggle-workflow.md) for the full walkthrough (uploading
datasets, notebook setup, troubleshooting).

### Shrinking large source videos

`make downsample` re-encodes a video (libx264, VBV-capped CRF, downscaled resolution/fps, mono
AAC audio) tuned for screen-recorded lectures — slides and little motion, not general video. It's
a lossy size reduction, unlike `extract`'s stream-copy, so use it upstream of extraction, not
instead of it. Defaults target ~200MB/hour; real screen recordings tend to land much smaller
(~43MB/hour observed) since CRF dominates on low-motion content. Tune with `MAX_WIDTH`, `FPS`,
`CRF`, `VIDEO_MAXRATE`, `VIDEO_BUFSIZE`, `AUDIO_BITRATE` (see the Makefile for defaults) if a
source has more motion or needs a different size/quality tradeoff.

```bash
make downsample INPUT=lecture.mp4                  # -> lecture-small.mp4
make downsample INPUT=lecture.mp4 OUTPUT=out.mp4    # explicit output path
```

### Trimming videos

`make trim` clips a video (or audio file) to a `[START, END]` timestamp range using `ffmpeg`
stream copy — no re-encode, so it's near-instant and preserves codecs/container. Because it
stream-copies, `START` snaps to the nearest preceding keyframe (MP4 uses an edit list to hide the
pre-roll). Provide `START`, `END`, or both.

```bash
make trim INPUT=lecture.mp4 START=27:00 END=1:30:00                     # -> lecture-trimmed.mp4
make trim INPUT=lecture.mp4 START=27:00 END=1:30:00 TRIM_SUFFIX=-small  # -> lecture-small.mp4
make trim INPUT=lecture.mp4 START=27:00 OUTPUT=out.mp4                  # explicit output path
```

### Transcribing bilingual/code-switched audio

The default `faster-whisper` backend is single-language and will mistranscribe audio that
switches between two languages mid-recording (e.g. Taglish lectures — Tagalog and English mixed
in the same talk). `faster-whisper-dual` runs two models over the same audio (one per language)
and fuses their output segment-by-segment, keeping whichever model was more confident
(`avg_logprob`) for each speech span — see
[`design/decisions.md`](design/decisions.md) ("Dual-model Taglish fusion") for why fusion is
segment-level rather than word-level.

```bash
make dual-transcript VIDEO=lecture.mp4
# equivalent to:
uv run python video_to_transcript.py lecture.mp4 --backend faster-whisper-dual \
    --opt model_a=models/faster-whisper-small --opt model_b=models/faster-whisper-small-tagalog \
    --device auto
```

Both models need to already exist locally (`make download-model MODEL=small` for an
off-the-shelf preset; `make convert-model` for a Hugging Face fine-tune that doesn't ship as a
`faster-whisper`/CTranslate2 checkpoint — see
[`design/converting-a-model.md`](design/converting-a-model.md)). Override which pair of models to
use with `DUAL_MODEL_A`/`DUAL_MODEL_B`.

### Running fully offline

`make transcribe`/`video-to-transcript`/`dual-transcript` all accept `OFFLINE=1`, which does two
things: passes `--offline` through to the CLI, and resolves a bare preset name (`MODEL=small`,
`DUAL_MODEL_A=tagalog`, ...) to its local model directory by looking it up in
[`models.env`](models.env) — so you don't have to spell out the full path on every invocation. A
value that's already a path bypasses the lookup and is used as-is, offline or not.

```bash
make transcribe AUDIO=lecture.mka MODEL=small OFFLINE=1
make dual-transcript VIDEO=lecture.mp4 DUAL_MODEL_A=small DUAL_MODEL_B=tagalog OFFLINE=1
```

`models.env` is a flat `MODEL_<NAME>=<path>` list (`MODEL_SMALL`, `MODEL_TAGALOG`, ...) committed
to the repo — `make download-model`/`make convert-model` print the exact line to add once a model
finishes downloading/converting. It's only consulted when `OFFLINE=1`; without it, a bare preset
name behaves exactly as before (fetched from Hugging Face Hub / the local cache).

No video/MP4 on hand? Try the audio-only demo instead:

```bash
make demo TEXT="whatever you want it to say"
```

## Features

- **Format-agnostic extraction** — no per-container branching; any video `ffmpeg` can demux
  works, output is always `.mka` (Matroska audio) regardless of source codec.
- **Video downsampling** — `make downsample` shrinks large screen-recorded source videos
  (re-encode, not stream-copy) before extraction/transcription; see "Shrinking large source
  videos" above.
- **Video trimming** — `make trim` clips a video or audio file to a `[START, END]` range via
  stream copy (no re-encode); see "Trimming videos" above.
- **Backend-agnostic transcription CLI** — `--backend` dispatches through a factory; adding a new
  transcription engine doesn't require touching the CLI, extraction, or formatting code. See
  [`design/adding-a-backend.md`](design/adding-a-backend.md).
- **Dual-model bilingual transcription** — `faster-whisper-dual` fuses two single-language models'
  output by per-segment confidence, for code-switched audio a single model mistranscribes; see
  "Transcribing bilingual/code-switched audio" above.
- **Fail loud, not silent** — missing `ffmpeg`, unreadable audio, unrecoverable transcription
  errors all raise and exit non-zero. The one deliberate exception is `--device auto`'s
  cuda→cpu fallback on model load.
- **Offline-friendly model loading** — `--model` accepts a local directory (via
  `make download-model`), which never touches the network — the actual fix for Kaggle
  re-downloading model weights every fresh session. `make transcribe`/`video-to-transcript`/
  `dual-transcript OFFLINE=1` resolve preset names to their local directory automatically via
  [`models.env`](models.env); see "Running fully offline" above.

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
- [`design/converting-a-model.md`](design/converting-a-model.md) — converting a Hugging Face
  Whisper fine-tune to a CTranslate2 model `faster-whisper`/`faster-whisper-dual` can load.
- [`design/kaggle-workflow.md`](design/kaggle-workflow.md) — step-by-step Kaggle runbook.

## Status

Personal-use tool, not a product. See `CLAUDE.md`'s "Known gaps" for what's deliberately not
built yet (batch/directory input, a `--language` flag, lossless-source re-encoding, ...).
