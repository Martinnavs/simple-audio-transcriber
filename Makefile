MODEL ?= small
DEVICE ?= auto
VOICE ?= en
SPEED ?= 150
OUTDIR ?= .tmp/demo
MODELS_DIR ?= models
MODELS_ENV ?= models.env
OFFLINE ?=
CONVERT_QUANT ?= int8_float16
DOWNSAMPLE_MAX_WIDTH ?= 1280
DOWNSAMPLE_FPS ?= 10
DOWNSAMPLE_CRF ?= 30
DOWNSAMPLE_VIDEO_MAXRATE ?= 360k
DOWNSAMPLE_VIDEO_BUFSIZE ?= 720k
DOWNSAMPLE_AUDIO_BITRATE ?= 64k
TRIM_SUFFIX ?= -trimmed
DUAL_MODEL_A ?= models/faster-whisper-small
DUAL_MODEL_B ?= models/faster-whisper-small-tagalog

# MODEL accepts either a preset size (small, tiny, ...) downloaded from
# Hugging Face Hub on first use, or a path to a pre-downloaded model
# directory from `make download-model` - the latter never touches the
# network. See design/decisions.md for why.

# OFFLINE=1 makes `transcribe`/`video-to-transcript`/`dual-transcript` pass
# --offline through to the CLI AND resolve any bare MODEL/DUAL_MODEL_A/
# DUAL_MODEL_B preset name (e.g. MODEL=small) to its local directory via
# MODELS_ENV (see models.env, scripts/resolve-model.sh) - so those recipes
# never touch the network. A value that's already a path bypasses lookup.

# uv only discovers pyenv-managed interpreters via PATH (pyenv shims), which
# most pyenv installs don't put there unless `pyenv init` is wired into the
# shell rc. Point uv straight at the pyenv-installed interpreter instead of
# requiring that global shell setup - but only if it's actually installed
# (`make install-python`), so a missing interpreter still fails with uv's own
# clear error rather than a bogus UV_PYTHON path.
PY_VERSION := $(shell cat .python-version 2>/dev/null)
PYENV_PYTHON := $(shell pyenv root 2>/dev/null)/versions/$(PY_VERSION)/bin/python
ifneq ($(wildcard $(PYENV_PYTHON)),)
export UV_PYTHON := $(PYENV_PYTHON)
endif

.PHONY: sync
sync: install-python
	uv sync

.PHONY: install-python
install-python:
	@PY_VERSION=$$(cat .python-version); \
	ERR=$$(mktemp); \
	if ! pyenv install --skip-existing "$$PY_VERSION" 2>"$$ERR"; then \
		cat "$$ERR"; \
		if grep -q "definition not found" "$$ERR"; then \
			echo ""; \
			echo "pyenv's bundled python-build doesn't know about $$PY_VERSION yet (stale package - on"; \
			echo "Arch, check 'pacman -Qi pyenv' vs upstream). To fix, either:"; \
			echo "  1. Update the pyenv package (e.g. sudo pacman -Syu pyenv), or"; \
			echo "  2. Manually add the missing definition:"; \
			echo "       mkdir -p \"\$$(pyenv root)/plugins/python-build/share/python-build\""; \
			echo "       curl -fsSL https://raw.githubusercontent.com/pyenv/pyenv/master/plugins/python-build/share/python-build/$$PY_VERSION \\"; \
			echo "         -o \"\$$(pyenv root)/plugins/python-build/share/python-build/$$PY_VERSION\""; \
			echo "Then re-run: make install-python"; \
		fi; \
		rm -f "$$ERR"; exit 1; \
	fi; \
	rm -f "$$ERR"

.PHONY: extract
extract:
	@if [ -z "$(INPUT)" ]; then \
		echo 'Usage: make extract INPUT=path/to/video.mp4 [OUTPUT=path/to/audio.mka]'; \
		exit 1; \
	fi
	uv run python -m audio_transcript_parser.extraction "$(INPUT)" $(if $(OUTPUT),"$(OUTPUT)")

.PHONY: downsample
downsample:
	@if [ -z "$(INPUT)" ]; then \
		echo 'Usage: make downsample INPUT=path/to/video.mp4 [OUTPUT=path/to/video-small.mp4]'; \
		exit 1; \
	fi
	uv run python -m audio_transcript_parser.downsample "$(INPUT)" $(if $(OUTPUT),"$(OUTPUT)") \
	    --max-width $(DOWNSAMPLE_MAX_WIDTH) --fps $(DOWNSAMPLE_FPS) --crf $(DOWNSAMPLE_CRF) \
	    --video-maxrate $(DOWNSAMPLE_VIDEO_MAXRATE) --video-bufsize $(DOWNSAMPLE_VIDEO_BUFSIZE) \
	    --audio-bitrate $(DOWNSAMPLE_AUDIO_BITRATE)

.PHONY: trim
trim:
	@if [ -z "$(INPUT)" ] || { [ -z "$(START)" ] && [ -z "$(END)" ]; }; then \
		echo 'Usage: make trim INPUT=path/to/video.mp4 [START=27:00] [END=1:30:00] [OUTPUT=path/to/out.mp4] [TRIM_SUFFIX=-trimmed]'; \
		exit 1; \
	fi
	uv run python -m audio_transcript_parser.trim "$(INPUT)" $(if $(OUTPUT),"$(OUTPUT)") \
	    $(if $(START),--start "$(START)") $(if $(END),--end "$(END)") \
	    --suffix="$(TRIM_SUFFIX)"

.PHONY: transcribe
transcribe:
	@if [ -z "$(AUDIO)" ]; then \
		echo 'Usage: make transcribe AUDIO=path/to/audio.mka [MODEL=small] [DEVICE=auto] [OFFLINE=1]'; \
		exit 1; \
	fi
	@OFFLINE_FLAG=""; \
	if [ -n "$(OFFLINE)" ]; then OFFLINE_FLAG="--offline"; fi; \
	MODEL_PATH=$$(scripts/resolve-model.sh "$(MODEL)" "$(MODELS_ENV)" "$(OFFLINE)"); \
	uv run python transcribe.py "$(AUDIO)" --model "$$MODEL_PATH" --device "$(DEVICE)" $$OFFLINE_FLAG

.PHONY: video-to-transcript
video-to-transcript:
	@if [ -z "$(VIDEO)" ]; then \
		echo 'Usage: make video-to-transcript VIDEO=path/to/video.mp4 [MODEL=small] [DEVICE=auto] [OFFLINE=1]'; \
		exit 1; \
	fi
	@OFFLINE_FLAG=""; \
	if [ -n "$(OFFLINE)" ]; then OFFLINE_FLAG="--offline"; fi; \
	MODEL_PATH=$$(scripts/resolve-model.sh "$(MODEL)" "$(MODELS_ENV)" "$(OFFLINE)"); \
	uv run python video_to_transcript.py "$(VIDEO)" --model "$$MODEL_PATH" --device "$(DEVICE)" $$OFFLINE_FLAG

.PHONY: dual-transcript
dual-transcript:
	@if [ -z "$(VIDEO)" ]; then \
		echo 'Usage: make dual-transcript VIDEO=path/to/video.mp4 [DUAL_MODEL_A=models/faster-whisper-small] [DUAL_MODEL_B=models/faster-whisper-small-tagalog] [DEVICE=auto] [OFFLINE=1]'; \
		exit 1; \
	fi
	@OFFLINE_FLAG=""; \
	if [ -n "$(OFFLINE)" ]; then OFFLINE_FLAG="--offline"; fi; \
	MODEL_A_PATH=$$(scripts/resolve-model.sh "$(DUAL_MODEL_A)" "$(MODELS_ENV)" "$(OFFLINE)"); \
	MODEL_B_PATH=$$(scripts/resolve-model.sh "$(DUAL_MODEL_B)" "$(MODELS_ENV)" "$(OFFLINE)"); \
	uv run python video_to_transcript.py "$(VIDEO)" --backend faster-whisper-dual \
	    --opt model_a=$$MODEL_A_PATH --opt model_b=$$MODEL_B_PATH --device "$(DEVICE)" $$OFFLINE_FLAG

.PHONY: demo
demo:
	@if [ -z "$(TEXT)" ]; then \
		echo 'Usage: make demo TEXT="text to speak" [MODEL=small] [DEVICE=auto] [VOICE=en] [SPEED=150]'; \
		exit 1; \
	fi
	mkdir -p $(OUTDIR)
	espeak-ng -v $(VOICE) -s $(SPEED) -w $(OUTDIR)/speech-raw.wav "$(TEXT)"
	ffmpeg -y -loglevel error -i $(OUTDIR)/speech-raw.wav -ar 16000 -ac 1 $(OUTDIR)/speech.wav
	uv run python transcribe.py $(OUTDIR)/speech.wav --model $(MODEL) --device $(DEVICE) --output $(OUTDIR)/speech.md
	@echo ""
	@echo "=== transcript ($(OUTDIR)/speech.md) ==="
	@cat $(OUTDIR)/speech.md

.PHONY: clean-demo
clean-demo:
	rm -rf $(OUTDIR)

.PHONY: convert-model
convert-model:
	@if [ -z "$(CONVERT_MODEL)" ] || [ -z "$(CONVERT_OUTPUT)" ]; then \
		echo 'Usage: make convert-model CONVERT_MODEL=LWobole/whisper-small-tagalog CONVERT_OUTPUT=models/faster-whisper-small-tagalog'; \
		exit 1; \
	fi
	uv run --with torch --with transformers --with "ctranslate2>=4" -- \
	    ct2-transformers-converter --model $(CONVERT_MODEL) --output_dir $(CONVERT_OUTPUT) \
	    --copy_files tokenizer.json preprocessor_config.json --quantization $(CONVERT_QUANT)
	@echo ""
	@echo "Converted to $(CONVERT_OUTPUT)"
	@echo "Use it as --opt model_a=$(CONVERT_OUTPUT) / --opt model_b=$(CONVERT_OUTPUT) with --backend faster-whisper-dual"
	@echo "See design/converting-a-model.md for details."
	@echo ""
	@echo "To use it via OFFLINE=1 (e.g. make dual-transcript DUAL_MODEL_A=<name> OFFLINE=1), add to $(MODELS_ENV):"
	@echo "  MODEL_<NAME>=$(CONVERT_OUTPUT)"

.PHONY: download-model
download-model:
	uv run python -m audio_transcript_parser.download_model $(MODEL) $(MODELS_DIR)/faster-whisper-$(MODEL)
	@echo ""
	@echo "Downloaded to $(MODELS_DIR)/faster-whisper-$(MODEL)"
	@echo "Use it with zero network calls via, e.g.:"
	@echo "  make demo TEXT=\"...\" MODEL=$(MODELS_DIR)/faster-whisper-$(MODEL)"
	@echo "  uv run python transcribe.py audio.wav --model $(MODELS_DIR)/faster-whisper-$(MODEL)"
	@echo "Upload this directory as its own Kaggle Dataset to reuse it across Kaggle sessions."
	@echo ""
	@echo "To use it via OFFLINE=1 (e.g. make transcribe MODEL=$(MODEL) OFFLINE=1), add to $(MODELS_ENV):"
	@echo "  MODEL_$$(echo $(MODEL) | tr '[:lower:]-' '[:upper:]_')=$(MODELS_DIR)/faster-whisper-$(MODEL)"
