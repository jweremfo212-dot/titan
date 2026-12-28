# AETHER Labs — AETHER 0.1

AETHER 0.1 is the first educational language-model implementation for AETHER Labs. It is a small decoder-only Transformer trained from randomly initialised weights using causal next-character prediction.

**This is an experimental foundation, not yet a capable assistant or a competitor to large language models.** Its purpose is to establish a reproducible training and inference pipeline that we can improve scientifically.

## What is implemented

- A character-level tokenizer (deliberately simple for the first experiment).
- A decoder-only Transformer with causal self-attention, residual connections, layer normalisation and feed-forward blocks.
- Training and validation loss.
- Reproducible random seeds.
- Checkpoint saving and loading.
- Autoregressive text generation.
- Unit tests for the tokenizer and model.

## Setup

Use Python 3.10 or newer. A CPU can run the small default configuration, although a CUDA-enabled PyTorch installation and GPU are preferable for longer experiments.

```bash
cd model
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install the PyTorch build appropriate for your CUDA version using the official selector at https://pytorch.org/get-started/locally/.

## Prepare data

Put a UTF-8 plain-text corpus at `model/data/input.txt`. Use text you have permission to use. Do not place secrets or personal data in the corpus.

The first tokenizer operates on characters, so it learns only the characters present in the training file. This is intentionally a small first step; a subword tokenizer will come later.

## Train

From the `model` directory:

```bash
python -m aether.train --data data/input.txt --steps 1000
```

Useful options:

```bash
python -m aether.train --help
```

The trainer writes a checkpoint to `checkpoints/aether-0.1-base.pt` by default. It includes model configuration, tokenizer vocabulary, model weights and training metadata.

## Generate text

```bash
python -m aether.sample --checkpoint checkpoints/aether-0.1-base.pt --prompt "Once upon a time"
```

The prompt must contain characters seen in the training corpus.

## Tests

```bash
pytest -q
```

## Initial model configuration

The default configuration is intentionally modest: 128-dimensional token embeddings, 4 Transformer blocks, 4 attention heads and a context length of 128 characters. The parameter count depends on the vocabulary size.

## Important limitations

- Character-level prediction is not modern subword language modelling.
- Training on a tiny corpus produces memorisation and weak text generation.
- A falling training loss alone does not demonstrate reasoning.
- This version has no instruction tuning, conversation protocol, tool use, retrieval, safety training or production inference server.
- No model checkpoint is committed to Git; trained weights should be stored separately.

## Research sequence

1. Verify the implementation and run a tiny overfit test.
2. Train on a legally usable, documented corpus.
3. Record validation loss and sample generations.
4. Introduce a subword tokenizer.
5. Scale the architecture and dataset only when compute and evaluation justify it.
6. Investigate instruction tuning and reasoning evaluation after pretraining is reliable.
