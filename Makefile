MODEL ?= small
DEVICE ?= auto
VOICE ?= en
SPEED ?= 150
OUTDIR ?= .tmp/demo
MODELS_DIR ?= models

# MODEL accepts either a preset size (small, tiny, ...) downloaded from
# Hugging Face Hub on first use, or a path to a pre-downloaded model
# directory from `make download-model` - the latter never touches the
# network. See design/decisions.md for why.

.PHONY: extract
extract:
	@if [ -z "$(INPUT)" ]; then \
		echo 'Usage: make extract INPUT=path/to/video.mp4 [OUTPUT=path/to/audio.mka]'; \
		exit 1; \
	fi
	uv run python -m audio_transcript_parser.extraction $(INPUT) $(OUTPUT)

.PHONY: video-to-transcript
video-to-transcript:
	@if [ -z "$(VIDEO)" ]; then \
		echo 'Usage: make video-to-transcript VIDEO=path/to/video.mp4 [MODEL=small] [DEVICE=auto]'; \
		exit 1; \
	fi
	uv run python video_to_transcript.py $(VIDEO) --model $(MODEL) --device $(DEVICE)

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

.PHONY: download-model
download-model:
	uv run python -m audio_transcript_parser.download_model $(MODEL) $(MODELS_DIR)/faster-whisper-$(MODEL)
	@echo ""
	@echo "Downloaded to $(MODELS_DIR)/faster-whisper-$(MODEL)"
	@echo "Use it with zero network calls via, e.g.:"
	@echo "  make demo TEXT=\"...\" MODEL=$(MODELS_DIR)/faster-whisper-$(MODEL)"
	@echo "  uv run python transcribe.py audio.wav --model $(MODELS_DIR)/faster-whisper-$(MODEL)"
	@echo "Upload this directory as its own Kaggle Dataset to reuse it across Kaggle sessions."
