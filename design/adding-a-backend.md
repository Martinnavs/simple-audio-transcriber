# Adding a new transcription backend

As of 2026-08-27 the CLI (`transcribe.py`) is genuinely backend-agnostic — `--backend` dispatches
through `audio_transcript_parser.transcription.factory`, and no backend-specific string is
hardcoded anywhere in the CLI. Before this, `main()` called `create_transcriber("faster-whisper",
...)` directly with faster-whisper-shaped kwargs; a second backend would have crashed with
`TypeError` the moment its constructor didn't accept `device=`/`local_files_only=`. If you're
reading this because you're about to add a second backend, that problem is already fixed — read
this doc, don't rediscover it.

## Steps

1. **Implement `Transcriber`** (`src/audio_transcript_parser/transcription/base.py`) in a new
   module under `transcription/`, e.g. `transcription/my_backend.py`:

   ```python
   from .base import Transcriber, TranscriptResult, TranscriptSegment

   class MyBackendTranscriber(Transcriber):
       def __init__(self, model_size_or_path: str = "...", **backend_specific_kwargs) -> None:
           ...

       def transcribe(self, audio_path: Path) -> TranscriptResult:
           if not audio_path.is_file():
               raise FileNotFoundError(f"audio file not found: {audio_path}")
           ...
           return TranscriptResult(segments=[...], language=..., duration=...)
   ```

   It's an `ABC`, not a `Protocol` (see `design/decisions.md`, "Implementation round: transcription
   stage") — instantiating without a working `transcribe()` fails immediately with `TypeError`,
   which is deliberate.

2. **Register it** in `transcription/factory.py`:

   ```python
   _BACKENDS: dict[str, type[Transcriber]] = {
       "faster-whisper": FasterWhisperTranscriber,
       "my-backend": MyBackendTranscriber,
   }
   ```

   That's it — `--backend my-backend` now works, `--help` lists it in `--backend`'s choices
   automatically (`list_backends()` reads `_BACKENDS` live), and nothing else in the CLI needs
   touching.

3. **Naming convention for the common CLI flags to reach your backend "for free"** — `transcribe.py`
   builds a config dict from `--model`/`--device`/`--offline` using these exact constructor
   parameter names, and (via `inspect.signature`) only forwards the ones your `__init__` actually
   declares — anything you don't accept is silently skipped, not an error:

   | CLI flag | forwarded as constructor kwarg | use it if your backend has... |
   |---|---|---|
   | `--model` | `model_size_or_path` | any notion of a model identifier or local path |
   | `--device` | `device` | a local-compute device choice (cpu/cuda) |
   | `--offline` | `local_files_only` | a "don't hit the network" cache-only mode |

   If your backend doesn't fit these (e.g. a cloud API backend has no `device` concept, but has
   `api_key`), just don't declare those params — the CLI won't force them on you. Everything else
   is reachable via `--opt key=value` (repeatable), passed straight through to your constructor
   **without** filtering — an unknown `--opt` key is a real error (fail loud), unlike the common
   flags. `--opt` values are auto-coerced: `true`/`false` → `bool`, `none` → `None`, else
   `int`/`float`/`str`.

4. **Test it.** Two tiers already established, follow the same pattern:

   - **Fast/mocked** (`tests/test_faster_whisper_backend.py` is the template): monkeypatch
     whatever underlying client/SDK your backend wraps (see `_make_fake_model_cls` there) so tests
     run in milliseconds with no real model, no network, no API key. Cover at minimum: successful
     transcription mapping to `TranscriptResult`, missing-file handling, and whatever
     fallback/retry logic you add (mirroring the `device="auto"` cuda→cpu fallback tested there).
   - **Real smoke test** (`tests/test_smoke.py` is the template): `@pytest.mark.slow`, opt-in via
     `pytest -m slow`, run against the committed `tests/fixtures/sample_short.wav` (a ~3.3s
     `espeak-ng`-generated clip of "The quick brown fox jumps over the lazy dog", so asserting on
     "quick"/"fox" in the output is a real correctness check, not just "did it run"). Only worth
     adding if the backend is cheap enough to actually run in CI/local dev (a paid cloud API
     backend probably isn't — skip the real smoke test for those rather than spending money on
     every test run).

   You do **not** need to re-test the `--backend`/`--opt`/common-flag-filtering machinery itself —
   `tests/test_transcribe_cli.py` already covers that generically against fake backends. Just test
   your backend's own logic.

## Worked example: wrapping `openai-whisper` (a genuinely different local engine)

Not installed, not added to `pyproject.toml` — this is a template to adapt, not code that runs
today. It pulls in `torch` (a large dependency, unlike faster-whisper/ctranslate2), so get explicit
buy-in from whoever's using this repo before adding it as a real dependency; don't install it
speculatively.

```python
# src/audio_transcript_parser/transcription/openai_whisper_backend.py
from __future__ import annotations

import logging
from pathlib import Path

import whisper  # pip install openai-whisper (pulls in torch)

from .base import Transcriber, TranscriptResult, TranscriptSegment

logger = logging.getLogger(__name__)


class OpenAIWhisperTranscriber(Transcriber):
    def __init__(
        self,
        model_size_or_path: str = "small",
        device: str = "auto",
        language: str | None = None,
    ) -> None:
        # openai-whisper's own device resolution doesn't distinguish "auto" the way
        # our device_used/compute_type_used convention does for faster-whisper - if you
        # want the same cuda-then-cpu-fallback behavior, resolve "auto" explicitly here
        # (e.g. via torch.cuda.is_available()) rather than passing "auto" straight through.
        resolved_device = device
        if device == "auto":
            import torch

            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

        self._language = language
        self._model = whisper.load_model(model_size_or_path, device=resolved_device)
        self.device_used = resolved_device

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        if not audio_path.is_file():
            raise FileNotFoundError(f"audio file not found: {audio_path}")

        result = self._model.transcribe(str(audio_path), language=self._language)

        segments = [
            TranscriptSegment(start=seg["start"], end=seg["end"], text=seg["text"].strip())
            for seg in result["segments"]
        ]

        return TranscriptResult(
            segments=segments,
            language=result.get("language"),
            duration=segments[-1].end if segments else 0.0,
        )
```

Register as `"openai-whisper": OpenAIWhisperTranscriber` in `factory.py`. Note `openai-whisper`
doesn't return an overall clip duration the way faster-whisper's `info.duration` does — the sketch
above approximates it from the last segment's end time, which is a real trade-off worth flagging in
a decisions.md entry if you actually build this (it'll be visibly wrong on trailing silence after
the last spoken segment).

## If you extend `TranscriptResult`

The contract is deliberately minimal today (`segments`, `language`, `duration` — no word-level
timestamps, confidence, or speaker labels; see `design/decisions.md`). If a new backend's natural
output includes something richer and you want to surface it, that's a real interface change
affecting `faster_whisper_backend.py` too (it'd need to either populate the new field or leave it
`None`/default) and the Markdown renderer (`formatting/markdown.py`) if you want it to actually show
up in the output. Don't add fields "just in case" for a backend you haven't built yet — YAGNI still
applies per-field, not just per-backend.
