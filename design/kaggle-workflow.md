# Running transcription on Kaggle: a walkthrough

This expands `spec.md` §8.2 into an actual step-by-step runbook — from "I have a lecture
recording on my laptop" to "I have a Markdown transcript downloaded from Kaggle." Read
`spec.md` §2/§3 first if you haven't — this whole flow exists because the dev machine's GPU
can't do CUDA inside WSL2 (Maxwell, unsupported), so real transcription runs happen on Kaggle's
free GPU instead, with the two stages deliberately decoupled behind a single audio file.

Do this whenever you actually want GPU-speed transcription of a real recording. For quick local
checks (does the pipeline run at all, does a new backend work), use `make demo` or
`video_to_transcript.py --device cpu` instead — no Kaggle round-trip needed.

## 0. Prerequisites

- The repo, locally, with `uv sync` already run at least once (so `uv.lock` is current).
- A Kaggle account with phone verification completed — **required for GPU access**, not just
  nice-to-have; unverified accounts can create notebooks but can't attach a GPU.
- Your source video, extracted locally first (Kaggle never sees the raw video):

  ```
  make extract INPUT=lecture.mp4 OUTPUT=lecture.mka
  ```

  Output is always `.mka` regardless of source format (mp4, mkv, ...) — see `decisions.md`
  ("Multi-format extraction") if you're wondering why. For a 1.5-hour lecture this is typically
  well under 200MB (screen-recording audio is already lossy-compressed; stream-copy doesn't
  change that).

## 1. Pre-download the model, once

Skip this only if you're fine re-downloading the model on every fresh Kaggle session (Kaggle
sessions don't persist `~/.cache`, so "just let it download" means paying that cost every time).

```
make download-model MODEL=small
```

Produces `models/faster-whisper-small/` locally. `MODEL` can be `tiny`/`small`/`medium`/... —
`small` is this project's default; `tiny` is fine for a first end-to-end dry run.

## 2. Upload three things as Kaggle Datasets

Kaggle Datasets → **New Dataset**, for each of the following. (Current Kaggle limits, checked
directly against Kaggle's docs: 200GB per dataset, max 50 top-level files before you need to
zip into an archive — none of these three come close to either limit.)

| What | Source | Suggested dataset name |
|---|---|---|
| The repo | The whole `audio-transcript-parser/` directory | `audio-transcript-parser` |
| The extracted audio | `lecture.mka` from step 0 | `lecture-audio` (one per recording) |
| The model | `models/faster-whisper-small/` from step 1 | `faster-whisper-small-ct2` (upload once, reuse forever) |

The model dataset only needs uploading **once** — reuse it across every future transcription
run/notebook, you don't re-upload it per lecture. The audio dataset is per-recording. The repo
dataset gets re-uploaded (new version) whenever the code changes.

All three mount read-only under `/kaggle/input/<dataset-name>/` once attached to a notebook.

## 3. Create the notebook

1. Kaggle → **Create** → **New Notebook**.
2. **Add Input** (right sidebar) → attach all three datasets from step 2.
3. **Settings** (right sidebar) → **Accelerator** → pick a GPU (T4 x2 or P100, whichever's
   available — anything Kaggle offers is Pascal-class or newer, which is the entire point).
4. Internet: leave **on**, unless you're deliberately testing the offline path (§5 below) —
   `pip install -e .` needs it for `faster-whisper`'s own dependencies even though the model
   itself won't touch the network.

## 4. Notebook cells

**Cell 1 — install** (copy the repo to a writable path first; `/kaggle/input/` is read-only,
and an editable install needs to write into the package):

```python
!cp -r /kaggle/input/audio-transcript-parser/audio-transcript-parser /kaggle/working/repo
%cd /kaggle/working/repo
!pip install -e .
```

Plain `pip`, not `uv` — Kaggle's base image doesn't guarantee `uv` is present, and the notebook
container is already an isolated, disposable environment, so `uv`'s reproducible-venv machinery
doesn't buy anything here. `pyproject.toml`'s dependencies are plain PEP 508, so stock `pip`
resolves them fine.

**Cell 2 — transcribe**, pointing `--model` straight at the mounted model dataset:

```python
!python transcribe.py /kaggle/input/lecture-audio/lecture.mka \
    --model /kaggle/input/faster-whisper-small-ct2 \
    --device cuda \
    --output /kaggle/working/lecture.md
```

`--model` as a local directory path means **zero network calls for the model** — confirmed
directly (no `httpx`/`huggingface` log lines with `-v` against a local path) — regardless of
whether internet is on or off for the session. `--device cuda` here is explicit rather than
`auto`; on Kaggle there's no reason to fall back to CPU, so let it fail loudly if the GPU somehow
isn't attached (a sign something's misconfigured in step 3.3) rather than silently running slow.

**Cell 3 (optional) — sanity check the output before downloading**:

```python
!cat /kaggle/working/lecture.md
```

## 5. Retrieve the transcript

Kaggle's file browser (left sidebar, **Output** tab under `/kaggle/working/`) lets you download
`lecture.md` directly, or add a cell that copies it somewhere else convenient. The notebook
session itself is disposable — once you have the `.md` file downloaded, you're done; nothing
else needs to persist.

## Re-running for another lecture

You don't redo steps 1–3 (model download, model dataset upload, repo dataset) each time — those
are one-time or infrequent. Per new lecture:

1. `make extract INPUT=<new lecture>.mp4` locally.
2. Upload the resulting `.mka` as a new (or new-version) audio dataset.
3. Reuse the same notebook (or a copy of it): swap the attached audio dataset, re-run both
   cells.

## Operational constraints worth knowing before you lean on this heavily

- **Kaggle's GPU quota is ~30 hours/week** and sessions have their own time limits. Fine for
  occasional single-lecture runs; if usage grows into "several lectures a day, every day," this
  becomes a real constraint worth revisiting (see `CLAUDE.md`'s known gaps — not addressed in
  the current design).
- **`~/.cache` doesn't persist between Kaggle sessions.** This is *why* step 1/2's pre-uploaded
  model dataset exists at all — without it, every fresh session re-downloads the model from
  Hugging Face Hub from scratch.
- **`/kaggle/input/` is read-only, unconditionally.** Don't try to `pip install -e .` directly
  against the mounted repo dataset path — it'll fail; the `cp` to `/kaggle/working/` in cell 1
  isn't optional.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `pip install -e .` fails on the mounted dataset path | Skipped the `cp` to `/kaggle/working/` — `/kaggle/input/` is read-only. |
| Model load raises `LocalEntryNotFoundError` | Only happens with `--offline` against a *preset size* (not a local `--model` directory) when that size isn't already cached — expected, fail-loud behavior, not a bug. Use the pre-uploaded model dataset instead. |
| `--device cuda` raises immediately instead of falling back | Expected — explicit `cuda` bypasses the `auto` fallback on purpose (see `decisions.md`, "Device selection"). If this fires on Kaggle, the GPU accelerator likely isn't actually attached (recheck notebook Settings), not a code bug. |
| Transcript's `Language` says `unknown`, body says `*No speech detected.*` | Valid output, not an error — VAD filtered out the entire clip. Worth listening to the source `.mka` directly to confirm it actually has audible speech before assuming a pipeline bug. |
