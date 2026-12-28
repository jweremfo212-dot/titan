# AETHER Labs — AETHER 0.2

**Motto: Beyond prediction, towards reasoning.**

AETHER 0.2 is an experimental decoder-only Transformer trained from randomly initialised weights. It introduces a deterministic byte-level BPE tokenizer while retaining support for the AETHER 0.1 character-tokenizer format.

This remains a small research and learning model, not a capable assistant or a competitor to large language models. The purpose is to build a reproducible training and evaluation pipeline and improve it through controlled experiments.

## What is implemented

- Byte-level BPE tokenizer with all 256 base byte values and a serialisable merge table.
- Optional character tokenizer for reproducing AETHER 0.1 experiments.
- Decoder-only Transformer with causal self-attention, residual connections, layer normalisation and feed-forward blocks.
- Training and validation loss, plus validation perplexity.
- Reproducible random seeds and gradient clipping.
- Model checkpoints containing weights, model configuration, tokenizer and training metadata.
- Autoregressive text generation from both BPE and legacy character checkpoints.

## Setup

Use Python 3.10 or newer.

```bash
cd model
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install the PyTorch build appropriate for your CUDA version using https://pytorch.org/get-started/locally/.

## Prepare data

Put a UTF-8 plain-text corpus at `model/data/input.txt`. Use text you have permission to use. Keep a record of the corpus source, licence, preprocessing, and any filtering. Do not place secrets or personal data in the corpus.

## Train AETHER 0.2

From the `model` directory:

```bash
python -m aether.train --data data/input.txt --tokenizer bpe --steps 1000
```

The defaults are 512 BPE merges, a context length of 128 tokens, 128-dimensional embeddings, 4 Transformer blocks and 4 attention heads. These are initial experimental settings, not proven optimal values.

The trainer reports corpus bytes, characters, token count, vocabulary size, parameter count, train loss, validation loss and validation perplexity. It saves to `checkpoints/aether-0.2-base.pt`.

Useful options:

```bash
python -m aether.train --help
```

To reproduce a character-tokenizer experiment:

```bash
python -m aether.train --tokenizer character --output checkpoints/aether-character-reproduction.pt
```

## Generate text

```bash
python -m aether.sample --checkpoint checkpoints/aether-0.2-base.pt --prompt "Once upon a time"
```

The sampler detects the tokenizer type from the checkpoint. It also supports older AETHER 0.1 checkpoints that do not contain a tokenizer type field.

## Tests

```bash
pytest -q
```

## Important limitations and next research steps

- The BPE implementation is deliberately simple and prioritises clarity and determinism over speed. Its repeated full-sequence scans will become inefficient on large corpora.
- Byte-level BPE guarantees that arbitrary UTF-8 input can be represented, but tokenisation quality depends on the corpus and merge count.
- A small corpus and short training run will produce weak generation and may encourage memorisation.
- Validation loss and perplexity measure next-token prediction, not reasoning ability.
- This version has no instruction tuning, conversation protocol, tool use, retrieval, safety training or production inference server.
- Trained weights are not committed to Git; store checkpoints separately and back them up.

Next: verify tokenizer correctness and speed, run tests, benchmark token compression, then perform a short training smoke test before scaling the model or dataset.


## Experiment records and baseline protocol

Experiment notes are stored in `model/experiments/`.

- `AETHER_0.1_EXPERIMENT_RECORD.md` records the first character-tokenizer experiment.
- `AETHER_0.2_SMOKE_TEST_RECORD.md` records the 100-step BPE training smoke test and tokenizer benchmark.
- `AETHER_0.2_BASELINE_PROTOCOL.md` defines the controlled 1,000-step baseline. This is a protocol, not a claim that the run has already happened.

Preserve checkpoints separately from source code. Before reusing an output path, copy or rename any checkpoint that must be retained. Colab runtime storage is temporary; verify a Drive or local backup rather than assuming a saved runtime checkpoint is persistent.


## Multi-book dataset experiment

A reproducible Project Gutenberg corpus builder is available at `data/prepare_corpus.py`. It creates separate training and held-out validation files. The training script accepts `--val-data` and fits BPE only on the training corpus. See `experiments/AETHER_0.2_MULTIBOOK_DATASET_PROTOCOL.md` for the controlled experiment settings and limitations.
