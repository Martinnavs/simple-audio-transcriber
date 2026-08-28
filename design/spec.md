# Audio Transcript Parser — Design Spec

## 1. Goal

Given a video file (MP4, MKV, or any other container `ffmpeg` can demux), produce a Markdown
transcript of its spoken audio:

1. Extract the audio track from the video.
2. Skip non-speech regions (silence / no-voice segments).
3. Transcribe the speech with `faster-whisper` (`small` model).
4. Write the result as a timestamped Markdown transcript.

See [`decisions.md`](./decisions.md) for the rationale behind each choice below and the alternatives considered.

## 2. Environment constraints driving the architecture

- Dev machine is WSL2 with a **GTX 960M (Maxwell, compute capability 5.0)**. NVIDIA's own CUDA-on-WSL docs state WSL2 GPU passthrough requires **Pascal or newer** — Maxwell is explicitly unsupported. This is a hard architecture cutoff, not a driver version problem, so **no local GPU acceleration is possible from WSL**.
- Even outside WSL, `ctranslate2` (faster-whisper's inference engine) has had fragile/inconsistent support for CC 5.0 across versions (dropped, then partially reintroduced with residual kernel bugs). Not worth chasing.
- System `python3` on the dev machine is 3.14; `ctranslate2` currently only ships wheels up to **Python 3.12**.
- **Kaggle notebooks provide a free, modern GPU** (Pascal+ class), sidestepping both problems above entirely — real transcription runs happen there.
- Kaggle's `/kaggle/input/` is **read-only** by design. An editable install must happen from a writable path (`/kaggle/working/`).

These constraints are why the pipeline is split into two independently runnable stages rather than one monolithic script.

## 3. Architecture

```
 Local machine (WSL)                          Kaggle notebook (GPU)
┌─────────────────────────┐                  ┌──────────────────────────────┐
│ video.mp4 / video.mkv    │                  │ /kaggle/input/<dataset>/     │
│      │                   │                  │   audio.mka                  │
│      ▼                   │                  │   audio-transcript-parser/   │  (read-only)
│ ffmpeg -vn -acodec copy  │   upload the     │      │                        │
│      │                   │   small audio    │      ▼ copy                  │
│      ▼                   │   file, not      │ /kaggle/working/repo/        │  (writable)
│ audio.mka  ──────────────┼──────────────────┼─►  pip install -e .          │
│ (original audio codec,   │   the video      │      │                        │
│  no re-encode)           │                  │      ▼                        │
└─────────────────────────┘                  │ python transcribe.py audio.mka │
                                              │      │                        │
                                              │      ▼                        │
                                              │ transcript.md                 │
                                              └──────────────────────────────┘
```

Extraction and transcription are deliberately decoupled behind the filesystem (a single audio file) so each stage runs in whatever environment can actually support it, and neither stage needs to know about the other's environment.

## 4. Package layout

```
audio-transcript-parser/
├── pyproject.toml
├── uv.lock
├── Makefile
├── design/
│   ├── spec.md
│   └── decisions.md
├── src/
│   └── audio_transcript_parser/
│       ├── __init__.py
│       ├── extraction/
│       │   ├── __init__.py
│       │   ├── __main__.py           # `python -m audio_transcript_parser.extraction <in> [out]`
│       │   └── ffmpeg_extract.py     # extract(input_path, output_path) -> Path
│       ├── transcription/
│       │   ├── __init__.py
│       │   ├── base.py               # Transcriber protocol, TranscriptSegment/Result
│       │   ├── factory.py            # create_transcriber(name, **config)
│       │   └── faster_whisper_backend.py
│       ├── formatting/
│       │   ├── __init__.py
│       │   └── markdown.py           # TranscriptResult -> .md string
│       ├── pipeline.py               # orchestrates transcribe + format (used by transcribe.py)
│       └── logging_setup.py
├── transcribe.py                     # CLI entry point, run on Kaggle (or locally on CPU)
└── tests/
    ├── conftest.py
    ├── test_extraction.py
    ├── test_pipeline.py              # uses a mock Transcriber
    ├── test_markdown.py
    └── fixtures/
        ├── sample_short.wav          # few-second real clip, for the opt-in smoke test
        ├── sample_video.mp4          # tiny synthetic video, AAC audio, for extraction tests
        ├── sample_video_opus.mkv     # tiny synthetic video, Opus audio, for extraction tests
        └── sample_video_noaudio.mp4  # tiny synthetic video, no audio stream (error-path test)
```

## 5. Transcription interface

The transcription engine is abstracted behind a small protocol so `faster-whisper` can later be swapped for a different backend (bigger model, different engine) without touching extraction, formatting, or the CLI.

```python
# transcription/base.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class TranscriptSegment:
    start: float   # seconds
    end: float     # seconds
    text: str

@dataclass(frozen=True)
class TranscriptResult:
    segments: list[TranscriptSegment]
    language: str | None
    duration: float  # seconds

class Transcriber(ABC):
    @abstractmethod
    def transcribe(self, audio_path: Path) -> TranscriptResult: ...
```

Implemented as an `ABC` rather than a structural `Protocol` — instantiating a subclass that hasn't implemented `transcribe()` fails immediately with `TypeError` instead of only at first use, which matters more here given this stage's robustness bar.

Backend configuration (model size, device, language, `vad_filter`, ...) is supplied at **construction time** via each concrete implementation's `__init__`, not passed into `transcribe()`. `transcribe()` only ever takes `audio_path` — callers configure a backend once and reuse it, rather than threading config through every call.

```python
# transcription/factory.py
def create_transcriber(name: str, **config) -> Transcriber:
    if name == "faster-whisper":
        return FasterWhisperTranscriber(**config)
    raise ValueError(f"unknown transcriber backend: {name}")
```

Only one backend (`faster-whisper`) is registered today. No word-level timestamps, confidence scores, or speaker labels in the contract — nothing downstream needs them yet; extend `TranscriptResult` when a real consumer does.

`FasterWhisperTranscriber` also exposes `device_used` and `compute_type_used` (str attributes, set after `__init__` resolves the `auto` device logic) — useful for logging what actually ran, and for testing the fallback logic without reaching into private state.

## 6. Stage details

### 6.1 Extraction (local, WSL)

- Implementation: subprocess call to the `ffmpeg` CLI, no Python wrapper library. Format-agnostic
  by construction — `extract(input_path, output_path) -> Path` doesn't branch on container type at
  all; MP4 and MKV are the two formats actually exercised (by fixture-backed tests), but nothing
  whitelists them specifically. Any container `ffmpeg` can demux works; anything it can't fails
  loud via `ffmpeg`'s own non-zero exit code, not a pre-validation layer on our side. No
  `Extractor` ABC/factory (unlike `Transcriber`) — there's nothing to swap here, one command
  handles every format.
- Command shape: `ffmpeg -i <input> -vn -acodec copy <output>` — **stream copy only**, no
  re-encode, no forced resample to 16kHz/mono, regardless of source container or audio codec.
  `faster-whisper` decodes and resamples internally (via PyAV/ffmpeg), so a pre-converted WAV is
  unnecessary and would often be *larger* than the original compressed audio track — re-encoding
  would work against the goal of a small file to upload to Kaggle. See
  [decisions.md](./decisions.md) ("Multi-format extraction") for why this holds even once MKV
  (and its wider range of audio codecs) entered scope, and why lossless-source re-encoding was
  considered and explicitly deferred rather than built preemptively.
- Output is always `.mka` (Matroska audio-only), regardless of the source container or audio
  codec — **not** derived from the source's codec/extension. Matroska accepts stream-copy from
  effectively any audio codec (confirmed empirically against AAC and Opus), which is what makes a
  single, unconditional output format possible without per-codec extension mapping or an
  `ffprobe` pre-check. `faster-whisper` (via PyAV) reads it back with no special handling, exactly
  like it already does for `.m4a`.
- Errors that should fail loudly: `ffmpeg` not found on `PATH`, input has no audio stream, non-zero
  `ffmpeg` exit code (confirmed empirically: a mismatched codec/container pairing and a genuinely
  audio-less input both produce a clear non-zero exit with a descriptive stderr message, not a
  silent empty file).

### 6.2 Transcription (Kaggle, or local CPU fallback)

- `FasterWhisperTranscriber` wraps `faster_whisper.WhisperModel`, model size `small` by default (overridable via `--model`, e.g. `tiny` for fast local smoke tests).
- `vad_filter=True` is passed straight through to faster-whisper's built-in Silero-VAD-based filtering — this *is* the "strip out no-voice" step. No separate denoising step for now (revisit only if `vad_filter` proves insufficient on real recordings — see [decisions.md](./decisions.md)).
- `language=None` (auto-detect) by default; faster-whisper detects from the first ~30s of audio.
- **Model sourcing** — `--model` accepts either:
  - a preset size (`tiny`, `small`, `medium`, ...): fetched from Hugging Face Hub on first use and cached under `~/.cache/huggingface/hub`. A *repeat* run with the same size does **not** re-download the weights — `faster_whisper`/`ctranslate2` reuse the cached blob, and the only network traffic is one lightweight API call to resolve the `main` branch to a commit hash (confirmed empirically: identical cache size before/after a rerun, ~1.7s model load dominated by loading into `ctranslate2`, not a multi-second HTTP transfer).
  - a filesystem path to an already-downloaded model directory: `faster_whisper.WhisperModel` checks `os.path.isdir(model_size_or_path)` *before* touching Hugging Face Hub at all, so pointing at a local directory means **zero network calls**, unconditionally — confirmed empirically (no `httpx`/`huggingface` log lines at all with `-v` against a local path, vs. exactly one such line for a preset size).
  - `make download-model MODEL=<size>` pre-fetches a model into `models/faster-whisper-<size>/` (via `python -m audio_transcript_parser.download_model`, wrapping `faster_whisper.utils.download_model(..., output_dir=...)`). Upload that directory as its own Kaggle Dataset and pass `--model /kaggle/input/<that-dataset>/` on Kaggle — see §8.2. This is the answer to "Kaggle re-downloading on every session": don't rely on the preset-size + HF-cache path there at all, since Kaggle sessions don't persist `~/.cache` between runs.
  - `--offline` (→ `local_files_only=True` on `WhisperModel`) only affects the preset-size path: skips the Hugging Face network check entirely and uses only what's already cached, raising `LocalEntryNotFoundError` (confirmed via direct test) instead of downloading if nothing's cached yet for that model — a clean, fail-loud error, not a hang. Meaningless (and ignored) when `--model` is already a local directory, since that path never touches the network regardless.
- Device selection: `--device auto|cuda|cpu` (default `auto`).
  - `auto`: attempt `device="cuda", compute_type="float16"`; on any exception during model load, log a warning and retry with `device="cpu", compute_type="int8"`.
  - Explicit `cuda`/`cpu` bypass the fallback entirely (constructor raises if that exact device fails) — used for testing the fallback logic itself.
  - `compute_type` can be overridden explicitly, but defaults to `float16` (cuda) / `int8` (cpu) either way.
  - This fallback only ever wraps *model loading*. A failure during `transcribe()` itself (e.g. corrupt audio) is not retried on another device — that's a different failure class and should fail loudly per §9.
- If VAD filtering removes all audio (no speech detected at all), that's a **valid result**, not an error: `TranscriptResult.segments` is empty, a `WARNING` is logged, and the Markdown output still gets written (see §6.3).
- Intermediate audio is never written by this stage — it consumes the extraction stage's output file directly. Any transient files faster-whisper itself needs go through `tempfile`, cleaned up after the run.

### 6.3 Formatting

`TranscriptResult` → Markdown string. Fixed template:

```markdown
# Transcript: <source filename>

- **Source**: <source filename>
- **Duration**: <HH:MM:SS>
- **Language**: <detected language, or "unknown">
- **Model**: faster-whisper (small)
- **Processed**: <ISO 8601 date>

---

**[00:00:00]** First segment text...

**[00:00:12]** Next segment text...
```

Timestamps are `[HH:MM:SS]` derived from each segment's `start`. If no speech was detected, the body is `*No speech detected.*` instead of segment lines, and `Language` reads `unknown`.

## 7. CLI surfaces

**Local extraction**

```
make extract INPUT=path/to/video.mp4 [OUTPUT=path/to/audio.mka]
```

Works the same for `.mkv` (or any other container `ffmpeg` can demux) as input — `INPUT` isn't
restricted to `.mp4`. Thin `Makefile` wrapper over a real Python entry point:

```
python -m audio_transcript_parser.extraction <input> [output]
```

Logic lives in Python (testable); Make just gives a memorable one-liner. `output` is optional on
both surfaces — when omitted, it defaults to `<input>` with its extension replaced by `.mka`,
unconditionally (not derived from the source's container or audio codec).

**Transcription (Kaggle or local)**

```
python transcribe.py <audio_path> [--backend faster-whisper] [--model small] [--device auto] \
    [--output path] [--offline] [--opt KEY=VALUE ...]
```

`--output` defaults to the input's basename with `.md`, in the same directory as the input (so on Kaggle, running against a file under `/kaggle/working/`, the transcript lands there too by default). `--model` also accepts a local directory (see §6.2); `--offline` only affects the preset-size path.

The CLI is backend-agnostic (see [decisions.md](./decisions.md), "Making the CLI actually backend-agnostic"): `--backend` selects the registered `Transcriber` implementation (`--help` always lists what's currently registered); `--model`/`--device`/`--offline` are forwarded to the backend's constructor only if it declares those exact parameter names (silently skipped otherwise — no crash if a future backend doesn't have a `device` concept); anything backend-specific beyond that goes through repeatable `--opt KEY=VALUE`, forwarded unfiltered so a typo there is a real, immediate error. See [`adding-a-backend.md`](./adding-a-backend.md) for the concrete steps and a worked example.

**Pre-downloading a model** (for repeated Kaggle runs without re-downloading each session)

```
make download-model MODEL=small [MODELS_DIR=models]
```

Wraps `python -m audio_transcript_parser.download_model <size> <output_dir>`. Produces `models/faster-whisper-<size>/` — upload that directory as its own Kaggle Dataset and point `--model` at its mount path (§8.2).

**Local demo** (no MP4/extraction needed — synthesizes speech from text via `espeak-ng`, already installed, and runs it straight through `transcribe.py`)

```
make demo TEXT="whatever you want it to say" [MODEL=small] [DEVICE=auto] [VOICE=en] [SPEED=150]
```

`MODEL` accepts a local model directory here too. Output in `.tmp/demo/`; `make clean-demo` removes it.

## 8. Environments

### 8.1 Local dev (WSL)

```
pyenv install 3.12.<latest>
pyenv local 3.12.<latest>
uv venv --python 3.12
uv sync          # installs from pyproject.toml / uv.lock
```

Used for: running `make extract`, and for the mocked test suite plus the opt-in real smoke test on CPU (`--device cpu`).

### 8.2 Kaggle (primary GPU environment)

1. Upload the repo as a Kaggle Dataset → mounts read-only at `/kaggle/input/<name>/`.
2. Upload the extracted audio file (from stage 6.1) the same way, or attach it alongside the repo dataset.
3. **Upload the model too, once**, so it never gets re-fetched per session: locally (or in one Kaggle session with internet on), run `make download-model MODEL=small`, then upload the resulting `models/faster-whisper-small/` directory as its own Kaggle Dataset (e.g. named `faster-whisper-small-ct2`). It only needs read access, so the fact `/kaggle/input/` is read-only is not a problem here — unlike the repo, this doesn't need copying to a writable path.
4. First notebook cell copies the *repo* to a writable path and installs it with plain pip (no `uv`, no venv — the notebook container is already an isolated environment, and `uv`'s presence on Kaggle isn't guaranteed):

   ```
   !cp -r /kaggle/input/<repo-dataset>/audio-transcript-parser /kaggle/working/repo
   %cd /kaggle/working/repo
   !pip install -e .
   ```

5. Run transcription, pointing `--model` straight at the mounted model dataset — no `--offline` needed, since a local directory never touches the network in the first place:

   ```
   !python transcribe.py /kaggle/input/<audio-dataset>/audio.mka \
       --model /kaggle/input/faster-whisper-small-ct2 \
       --output /kaggle/working/transcript.md
   ```

   Falling back to a preset size (`--model small`) works too, but re-downloads on every fresh Kaggle session since `~/.cache` doesn't persist — the pre-uploaded model dataset above is what actually solves that.

`pyproject.toml` dependencies are declared as plain PEP 508 requirements, so stock `pip install -e .` resolves them without needing `uv`-specific lockfile handling.

**Future optimization (not built now):** if `uv` turns out to be available/installable on Kaggle and install speed becomes a problem, `pip install uv && uv pip install -e .` is a drop-in replacement for step 3 against the same `pyproject.toml` — no package restructuring needed to adopt it later.

## 9. Logging & error handling

- Stdlib `logging`, `-v`/`--verbose` flag for `DEBUG`, otherwise `INFO`-level stage progress (`extracting audio...`, `transcribing...`, `writing markdown...`).
- **Fail loudly**: any unrecoverable error (missing `ffmpeg`, no audio stream, corrupt/unreadable audio, unrecoverable transcription error) raises and exits non-zero. No silent partial output — single-file mode means there's no batch to protect from one bad file, so hiding failures only hides problems.
- The one built-in *recoverable* failure is CUDA init failure under `--device auto`, which logs a warning and falls back to CPU rather than raising.

## 10. Testing

- Pipeline/formatting tests mock the `Transcriber` protocol — fast, no model weights, run in CI/every commit.
- Extraction tests run real `ffmpeg` against a tiny fixture video.
- One real end-to-end smoke test against actual `faster-whisper` (CPU), marked `@pytest.mark.slow` / opt-in, since it needs model weights downloaded — not run by default.

## 11. Out of scope / deferred

- Batch or directory input (single file only for now).
- Conditional re-encoding of lossless/uncompressed source audio tracks (PCM, FLAC, TrueHD, DTS-HD
  MA, ...) down to a smaller lossy codec before upload — deferred; the actual input profile
  (screen-recorded lectures, single voice track) never produces one, so this would be solving a
  hypothetical. Revisit only if a real lossless-source file actually shows up.
- Explicit denoising step (spectral gating, `noisereduce`, etc.) — only revisit if `vad_filter` alone proves insufficient on real recordings.
- Additional transcription backends beyond `faster-whisper` — the factory/protocol exists specifically so this is additive later, not a design change.
- Word-level timestamps, confidence scores, speaker diarization — not part of `TranscriptResult` today.
- Native Windows GPU execution path — deprioritized in favor of Kaggle; the CC 5.0 fragility notes in [decisions.md](./decisions.md) are kept for reference if this is ever revisited.
