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

## When the checkpoint has no `tokenizer.json`

Verified against `LWobole/whisper-small-tagalog` (2026-09-01): `ct2-transformers-converter` needs
`tokenizer.json` (the "fast" tokenizer format) to build its vocabulary spec — this is a hard
requirement inside the converter itself, not just the `--copy_files` convenience list. Some
published fine-tunes only ship the older `vocab.json`/`merges.txt`/`tokenizer_config.json` files
(a "slow" tokenizer), and pointing `--model` straight at the HF repo id fails with:

```
ValueError: File tokenizer.json does not exist in model <repo-id>
```

Fix: materialize a local copy of the checkpoint with a generated `tokenizer.json`, then convert
from that local directory instead of the repo id.

```
uv run --with torch --with transformers --with huggingface_hub -- python -c "
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

local_dir = 'models/_tagalog-src'  # scratch checkout, delete after converting
snapshot_download('LWobole/whisper-small-tagalog', local_dir=local_dir)
AutoTokenizer.from_pretrained('LWobole/whisper-small-tagalog', use_fast=True).save_pretrained(local_dir)
"
uv run --with torch --with transformers --with "ctranslate2>=4" -- \
    ct2-transformers-converter --model models/_tagalog-src --output_dir models/faster-whisper-small-tagalog \
    --copy_files tokenizer.json preprocessor_config.json --quantization int8_float16
```

`AutoTokenizer.from_pretrained(..., use_fast=True)` auto-converts Whisper's BPE slow tokenizer
(vocab.json + merges.txt) to the fast format in memory — no external tool needed — and
`save_pretrained` writes the resulting `tokenizer.json` alongside the original files. This is
checkpoint-specific: only needed when the source repo lacks `tokenizer.json` in the first place
(check the repo's file list before assuming this step is required).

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
