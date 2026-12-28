# AETHER-0.1-Base — Experiment Record

**Project:** AETHER Labs  
**Motto:** Beyond prediction, towards reasoning.  
**Experiment date:** 2026-12-28  
**Status:** Initial training run completed; checkpoint saved and text generation tested.

## 1. Purpose

AETHER-0.1-Base is a small educational decoder-only Transformer trained from random initialisation. The experiment establishes a reproducible starting point for the AETHER model family. It is a research prototype, not a capable general-purpose assistant and not a reasoning model.

## 2. Model configuration

| Component | Configuration |
|---|---|
| Architecture | Decoder-only Transformer |
| Initialisation | Random |
| Tokenisation | Character-level |
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Context length | 128 tokens |
| Dropout | 0.1 |
| Optimiser | AdamW |
| Learning rate | 3e-4 |
| Batch size | 32 |
| Training steps | 1,000 (requested configuration) |
| Gradient clipping | 1.0 |
| Validation split | 10% |
| Random seed | 1337 |

The implementation uses pre-layer normalisation, causal self-attention, GELU feed-forward layers, residual connections, and tied token-embedding/output weights.

## 3. Training data

- **Source text:** *Alice's Adventures in Wonderland* by Lewis Carroll.
- **Source:** Project Gutenberg, plain-text edition: https://www.gutenberg.org/files/11/11-0.txt
- **Prepared corpus:** Gutenberg header and footer removed; saved as UTF-8 text.
- **Corpus size:** 144,599 characters.
- **Local training file:** `model/data/input.txt`

This is a small, single-work corpus. It is suitable for a first pipeline experiment, but it is not sufficiently diverse for general language modelling.

## 4. Compute environment

- **Platform:** Google Colab
- **GPU:** NVIDIA Tesla T4
- **PyTorch:** 2.14.1+cu130
- **CUDA:** Available; training code selects CUDA when available.

## 5. Engineering verification

The project test suite reported **8 passing tests**:

1. Tokenizer round-trip.
2. Tokenizer rejects unknown characters.
3. Model forward pass and loss.
4. Causal attention cannot access future tokens.
5. Token embedding and output head are tied.
6. Model rejects mismatched targets.
7. Generation extends the sequence.
8. Generation rejects an empty prompt.

These tests verify important implementation behaviour; they do not establish language understanding or reasoning ability.

## 6. Training artifact

- **Checkpoint:** `model/checkpoints/aether-0.1-base.pt`
- **Reported file size:** 3,220.96 KB
- **Checkpoint existence:** Verified in the Colab runtime.
- **Generation:** Checkpoint loaded successfully and produced a sample continuation from the prompt `Alice was beginning to`.

The generated sample contained some recognisable words and dialogue-like patterns, but was mostly incoherent and included malformed words and sentence structure. This is consistent with the limited scale, character-level tokenisation, short training run, and narrow dataset.

## 7. Results and limitations

**What this experiment demonstrated**
- The model implementation can be instantiated from random initialisation.
- The training pipeline can process a text corpus.
- A checkpoint can be saved and loaded.
- The model can generate text from a prompt.
- The unit tests pass.

**What it did not demonstrate**
- Reliable language generation.
- Factual reliability.
- Instruction following.
- Mathematical or logical reasoning.
- General intelligence or understanding.

**Training and validation loss:** Not recorded in this experiment note. Add the final Colab loss output if it is still available; do not estimate or reconstruct these values.

## 8. Reproducibility and preservation

To reproduce the experiment, use the source code in this repository's `model/` directory, prepare the corpus at `model/data/input.txt`, install `model/requirements.txt`, and run:

```bash
cd model
python -m aether.train --steps 1000
```

To sample from the saved checkpoint:

```bash
cd model
python -m aether.sample \
  --checkpoint checkpoints/aether-0.1-base.pt \
  --prompt "Alice was beginning to" \
  --tokens 300 \
  --temperature 0.8 \
  --top-k 40
```

The checkpoint was saved in the Colab runtime. Colab storage is temporary, so the checkpoint must also be copied to persistent storage (for example, Google Drive) or downloaded and backed up. The repository's `.gitignore` excludes checkpoints and the local training text; therefore, this source-code commit does **not** itself preserve those binary/data artifacts.

## 9. Next research direction

AETHER 0.2 may investigate subword tokenisation (such as BPE), a broader properly licensed corpus, stronger evaluation, checkpoint/resume support, and carefully scaled model configurations. These are proposals, not completed changes.

---

**Recordkeeping note:** This document records the experiment using the information available on 2026-12-28. The final loss values and a persistent off-Colab backup of the checkpoint remain to be added/verified.
