# AETHER 0.2 inside TITAN — experimental integration

AETHER 0.2 is included as a research model option, isolated from TITAN's production provider routing.

## Current state

- The AETHER 0.2 model, BPE tokenizer, trainer and sampler source live under `model/aether/`.
- TITAN exposes an explicit **AETHER 0.2 · Experimental** model choice and a health/status endpoint.
- The production chat API deliberately returns HTTP 503 for AETHER until a trained checkpoint and an inference runtime are installed. It never silently falls back to Gemini or another provider.
- No checkpoint is bundled or committed. The small Transformer is a research prototype, not a capable assistant.

## Train a checkpoint

Use a separate Python environment (Colab or a machine with PyTorch). From `model/`:

```bash
pip install -r requirements.txt
# Place a permitted UTF-8 text corpus at data/input.txt
python -m aether.train --data data/input.txt --tokenizer bpe --steps 1000
python -m aether.sample --checkpoint checkpoints/aether-0.2-base.pt --prompt "The nature of intelligence"
```

The checkpoint is written to `model/checkpoints/aether-0.2-base.pt`. Do not commit it to Git. The current Render API image does not install PyTorch or load checkpoints; connecting a trained checkpoint to a dedicated inference service is the next step.

## API

- `GET /api/aether/status` reports whether a checkpoint path has been configured and exists.
- `POST /api/chat` with `provider: "aether"` is strict and returns a clear 503 while inference is unavailable.
