# AETHER 0.2 — Baseline Training Protocol

**Project:** AETHER Labs  
**Motto:** Beyond prediction, towards reasoning.  
**Branch:** `aether-0.2`  
**Protocol status:** Proposed first extended baseline; run not yet completed.

## 1. Objective

Establish a reproducible baseline for AETHER 0.2 using the current byte-level BPE tokenizer and small decoder-only Transformer. The immediate objective is to measure whether longer training improves held-out next-token prediction and generated-text quality without changing the architecture.

This experiment is not intended to demonstrate reasoning or general intelligence.

## 2. Fixed configuration

Use the current `aether.train` defaults unless explicitly overridden:

| Setting | Value |
|---|---:|
| Dataset | Cleaned *Alice's Adventures in Wonderland* |
| Tokenizer | Byte-level BPE |
| BPE merges | 512 |
| Minimum BPE pair frequency | 2 |
| Model parameters | 908,032 with current corpus/config |
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Context length | 128 |
| Batch size | 32 |
| Dropout | 0.1 |
| Optimiser | AdamW |
| Learning rate | 3e-4 |
| Gradient clipping | 1.0 |
| Validation fraction | 0.10 |
| Random seed | 1337 |
| Training steps | 1,000 |
| Evaluation interval | 100 |
| Evaluation batches per split | 20 |

The exact vocabulary size and parameter count depend on the tokenizer and corpus; record the values printed by the actual run.

## 3. Preserve the smoke-test checkpoint

The smoke test was saved to `checkpoints/aether-0.2-base.pt`. Before the extended run, rename or copy it to:

`checkpoints/aether-0.2-smoke-100steps.pt`

Do not overwrite the only copy. Colab runtimes are temporary, so also download the checkpoint or copy it to persistent Google Drive storage if it needs to survive a runtime reset.

## 4. Run command

From the `model` directory:

```bash
python -m aether.train \
  --tokenizer bpe \
  --bpe-merges 512 \
  --bpe-min-frequency 2 \
  --steps 1000 \
  --batch-size 32 \
  --block-size 128 \
  --n-embd 128 \
  --n-layer 4 \
  --n-head 4 \
  --dropout 0.1 \
  --learning-rate 3e-4 \
  --eval-interval 100 \
  --eval-iters 20 \
  --val-fraction 0.1 \
  --seed 1337 \
  --output checkpoints/aether-0.2-base-1000steps.pt
```

Use the actual command-line interface in the checked-out branch. Do not change multiple hyperparameters during this baseline.

## 5. Record and evaluate

Capture:
- hardware, PyTorch and CUDA versions;
- dataset source, preprocessing, character count and UTF-8 byte count;
- tokenizer type, merge count, vocabulary size and encoded token count;
- model parameter count and all configuration values;
- training and validation loss at every evaluation point;
- validation perplexity;
- total training duration, if available;
- checkpoint path and whether a persistent backup was verified;
- generated samples from fixed prompts, including the sampling temperature and top-k setting.

Use the same prompt for the smoke-test and extended-run samples:

`Alice was beginning to`

Generate 300 tokens with temperature 0.8 and top-k 40. Compare grammar, coherence, repetition and malformed-word frequency qualitatively. A single sample is illustrative, not a robust evaluation benchmark.

## 6. Interpretation rules

- Falling training and validation loss is encouraging.
- If training loss falls while validation loss rises persistently, investigate overfitting.
- If both losses plateau, consider data, optimisation, context length or model capacity in a separate controlled experiment.
- Perplexity is meaningful for comparing runs only when the evaluation data and tokenisation/evaluation procedure are compatible.
- Do not directly compare raw character-token and BPE-token loss values as if they measured the same task.
- Lower validation loss does not prove reasoning ability.
- A single short book is inadequate evidence of general-purpose language capability.

## 7. Decision after the baseline

After recording the 1,000-step run, decide on the next experiment based on evidence. Prefer changing one major factor at a time. Potential future investigations include a larger and more diverse rights-cleared corpus, improved checkpoint/resume and logging, tokenizer efficiency, context length, and model capacity. These are future proposals, not part of this baseline.
