# audio-transcript-parser

MP4 → extract audio → skip non-speech → transcribe (faster-whisper) → Markdown transcript.
Personal-use tool, not a product. Read `design/spec.md` (what/how) and `design/decisions.md`
(why, alternatives considered, evidence) before making architectural changes — most "obvious"
alternatives were already considered and rejected for a documented reason. Don't re-litigate a
decision there without reading its rationale first.

## Current status (2026-08-28)

**Built and tested:** both stages.

- Transcription — `src/audio_transcript_parser/{transcription, formatting}/`, `pipeline.py`, root
  `transcribe.py` CLI. Backend-agnostic: `Transcriber` ABC + factory + a CLI that dispatches by
  name (`--backend`), not a hardcoded string. One real backend registered (`faster-whisper`). See
  `design/adding-a-backend.md` before adding a second one — the CLI wiring,
  common-flag-forwarding convention, and test patterns are already established there.
- Extraction — `src/audio_transcript_parser/extraction/` (`ffmpeg_extract.py` + `__main__.py`),
  `make extract`. Format-agnostic by construction (no per-format branching, no `Extractor`
  ABC/factory — there's nothing to swap, one `ffmpeg -vn -acodec copy` command handles any
  container `ffmpeg` can demux). MP4 and MKV are the two formats actually covered by
  fixture-backed tests. **Output is always `.mka`** (Matroska audio-only), regardless of source
  container/codec — not `.m4a`. See `design/decisions.md` ("Multi-format extraction") before
  touching this: the `.mka`-always choice, the "no re-encode ever" choice, and why both are
  narrower/broader than they might first look are all load-bearing decisions there, not
  oversights.

- Local wiring — root `video_to_transcript.py` (`make video-to-transcript VIDEO=...`) chains
  `extraction.extract()` + transcription for the CPU-only/local-dev path, without modifying
  either stage. The primary two-environment workflow (WSL extracts, Kaggle transcribes) is still
  a manual handoff via `make extract` + `transcribe.py` run separately — see `spec.md` §3; this
  script doesn't replace that, it's a convenience for when both stages run on the same machine.

## Load-bearing facts (verified, not assumed — don't re-propose alternatives without re-checking)

- **The dev machine's GPU (GTX 960M, Maxwell) cannot do CUDA inside WSL2** — confirmed directly
  against NVIDIA's own CUDA-on-WSL docs: WSL2 GPU passthrough requires Pascal or newer, full stop,
  independent of driver version. This is *why* the architecture splits across two environments
  (WSL extracts, Kaggle transcribes) rather than doing everything locally. If a future task
  involves GPU work on this machine, re-verify hardware before assuming local GPU is available —
  don't reuse this fact for a *different* machine without re-checking.
- **`ctranslate2` (faster-whisper's engine) has no Python 3.13/3.14 wheels** — this repo is pinned
  to Python 3.12 via `pyenv` (`.python-version`) + `uv`. Don't "helpfully" bump the Python version
  without checking `ctranslate2`'s current wheel support first.
- **A rerun does NOT re-download the model** — verified empirically (cache directory size
  unchanged, one lightweight metadata HTTP call, ~1.7s load time). Don't assume caching is broken
  if you see an HTTP log line; check what it's actually a call *to* before treating it as a bug.
- **`--model` accepts a local directory, not just a preset size** — `faster_whisper.WhisperModel`
  checks `os.path.isdir()` before ever touching Hugging Face Hub. `make download-model MODEL=<size>`
  pre-fetches one. This is the actual fix for "Kaggle re-downloads every session" (Kaggle sessions
  don't persist `~/.cache`) — upload the downloaded directory as its own Kaggle Dataset and point
  `--model` at the mount path. Don't reach for `--offline` as the Kaggle fix; it only helps the
  preset-size path and still needs the cache populated inside that same session.
- **`/kaggle/input/` is read-only** — an editable `pip install -e .` needs the repo copied to
  `/kaggle/working/` first. The model dataset doesn't need copying (read-only is fine for weights).
- **Stream-copying a mismatched codec/container fails hard, doesn't silently produce garbage** —
  verified empirically (`ffmpeg` exit 234, clear stderr) for both "wrong codec for this container"
  (e.g. Opus into `.m4a`/`.wav`) and "no audio stream at all." This is *why* extraction's output is
  always `.mka` rather than an extension derived from the source: `.mka` is the one container that
  accepted stream-copy from every codec tested (AAC, Opus) with no per-codec mapping needed.
- **Real inputs are screen-recorded lectures** (single voice track, no music) — this is *why*
  extraction never re-encodes, even conditionally for hypothetically-lossless sources: real
  screen recorders default to lossy audio (AAC), so stream-copy alone already produces ~90–200MB
  for 1.5 hours, comfortably within Kaggle's actual dataset limit (200GB, confirmed directly
  against Kaggle's docs in 2026-08 — not assumed). Don't reintroduce a lossless-source re-encode
  path without a real file that needs it; see `design/decisions.md` ("Multi-format extraction").

## Conventions to keep

- **Fail loudly.** No silent partial success, no swallowed exceptions. The one deliberate exception
  is `--device auto`'s cuda→cpu fallback, which is a real, explicit, logged retry — not a general
  license to add more silent fallbacks elsewhere.
- **`ABC`, not `Protocol`**, for the `Transcriber` contract — instantiating an incomplete backend
  should fail immediately (`TypeError`), not silently pass until first use.
- **Config lives on the backend's `__init__`, not on `transcribe(audio_path)`** — a caller
  configures a backend once and reuses it.
- **No comments explaining *what* code does.** Only *why*, when it's a non-obvious constraint (see
  the existing codebase for the level of comment density expected — it's sparse on purpose).
- **Empirically verify claims about external systems before building on them** — this project's
  history is full of "I assumed X, checked, X was wrong, changed the design" (Maxwell/WSL2,
  model caching, `/kaggle/input` read-only). Keep doing that; don't start trusting library docs or
  your own priors over actually running the thing.

## Running things

```
uv sync                          # install deps into .venv (Python 3.12 via pyenv)
make downsample INPUT=video.mp4  # optional: shrink a large screen-recording before extraction
make trim INPUT=video.mp4 START=27:00 END=1:30:00  # optional: stream-copy trim to [START, END]
make extract INPUT=video.mp4     # ffmpeg stream-copy -> <video>.mka (also takes .mkv, etc.)
make transcribe AUDIO=audio.mka  # audio -> transcript only
make video-to-transcript VIDEO=video.mp4   # extract + transcribe chained, local CPU/dev path
make dual-transcript VIDEO=video.mp4       # extract + transcribe with faster-whisper-dual (bilingual/code-switched audio)
uv run pytest                    # fast mocked tests (~0.1s, no model/network)
uv run pytest -m slow            # + real end-to-end test against faster-whisper (tiny model, CPU)
make demo TEXT="..."             # espeak-ng -> ffmpeg -> transcribe.py, no MP4/audio file needed
make download-model MODEL=small  # pre-fetch a model to models/faster-whisper-small/ for offline/Kaggle use
make convert-model CONVERT_MODEL=... CONVERT_OUTPUT=...  # HF Whisper fine-tune -> faster-whisper/CTranslate2
# add OFFLINE=1 to transcribe/video-to-transcript/dual-transcript to force local-only model
# loading, resolving MODEL/DUAL_MODEL_A/DUAL_MODEL_B preset names via models.env
```

## Known gaps (not oversights — just not done yet; don't silently "fix" without discussing)

- No conditional re-encode for lossless/uncompressed source audio (PCM, FLAC, TrueHD, DTS-HD MA)
  — deferred, real inputs (screen-recorded lectures) never produce one. See `design/spec.md` §11.
- No `--language` CLI flag (the constructor param exists on `FasterWhisperTranscriber`, just not
  wired to the CLI — auto-detect only, by deliberate choice, see decisions.md).
- Single-file input only, no batch/directory processing (deliberate, see decisions.md).
- Kaggle's GPU quota (~30h/week) and session time limits are a real operational constraint on this
  design that hasn't been addressed anywhere in the code — worth surfacing to the user again if
  usage patterns change (e.g. moving from occasional single files to regular batches).
