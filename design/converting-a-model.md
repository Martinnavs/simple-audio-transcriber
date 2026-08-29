# Converting a Hugging Face Whisper checkpoint to CTranslate2

`faster-whisper` only loads CTranslate2-format models. Most Whisper fine-tunes published on Hugging
Face (e.g. `LWobole/whisper-small-tagalog`) are plain `transformers`-format checkpoints
(`WhisperForConditionalGeneration` + safetensors weights) — not yet converted. This is exactly what
Systran's own `Systran/faster-whisper-*` models are: `openai/whisper-*` run through the same
converter this doc uses.

## Converting

```
make convert-model CONVERT_MODEL=LWobole/whisper-small-tagalog \
    CONVERT_OUTPUT=models/faster-whisper-small-tagalog
```

Wraps:

```
uv run --with torch --with transformers --with "ctranslate2>=4" -- \
    ct2-transformers-converter --model <CONVERT_MODEL> --output_dir <CONVERT_OUTPUT> \
    --copy_files tokenizer.json preprocessor_config.json --quantization int8_float16
```

**Why `uv run --with ...` instead of adding these as project dependencies**: `torch` in particular
is a large dependency needed *only* to load a `transformers` checkpoint for conversion — never at
transcription runtime, on either the WSL or Kaggle side. `uv run --with <pkg>` builds a throwaway
environment layered on top of the project's own venv for just this one command; it never touches
`pyproject.toml`/`uv.lock`. This keeps the real runtime install (what `uv sync` and Kaggle's
`pip install -e .` pull in) exactly as lean as it is today — matching this project's existing stance
in `design/decisions.md` that `torch` needs explicit buy-in before becoming a real dependency (see
`design/adding-a-backend.md`'s `openai-whisper` worked example, which flags the same concern).

**Why `int8_float16` quantization**: works for both a CPU load (`int8`) and a GPU load (`float16`)
later, without re-converting — the same choice Systran's own published conversions use. `faster-whisper`
resolves the actual `compute_type` at model-load time (see `FasterWhisperTranscriber`), independent
of how the CTranslate2 weights were quantized at conversion time.

**This only needs running once per source checkpoint.** The output directory (`CONVERT_OUTPUT`) is
the real deliverable — treat it exactly like `make download-model`'s output: point `--opt
model_a=<dir>` / `--opt model_b=<dir>` at it (see `faster-whisper-dual` in
`design/adding-a-backend.md`... actually see `transcription/dual_confidence_backend.py`), or upload
it as its own Kaggle Dataset for the GPU side, same as any pre-downloaded faster-whisper model
(spec.md §8.2).

## Verifying the conversion worked

```
uv run python -c "
from faster_whisper import WhisperModel
m = WhisperModel('models/faster-whisper-small-tagalog', device='cpu', compute_type='int8')
print('loaded OK')
"
```

A local directory never touches the network (see `design/decisions.md`, "Model caching & offline
support") — if this loads without error, the conversion is usable as-is via `--model` (single-backend)
or `--opt model_a=...`/`--opt model_b=...` (`faster-whisper-dual`).
