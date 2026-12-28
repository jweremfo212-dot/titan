# AETHER 0.5 — Initial Codebase Audit

**Branch:** `aether-0.5`  
**Audit status:** Initial source inspection completed.  
**Training status:** AETHER 0.5 training has not started.

## 1. Files inspected

- `model/aether/config.py`
- `model/aether/model.py`
- `model/aether/bpe_tokenizer.py`
- `model/aether/train.py`
- `model/tests/test_model.py`
- `model/tests/test_bpe_tokenizer.py`

## 2. Findings

### Configuration

`ModelConfig` already accepts arbitrary vocabulary size, context length, embedding dimension, layer count, head count, and dropout. It validates positive dimensions and divisibility of embedding dimension by head count. The proposed AETHER 0.5 architecture can therefore be represented without changing the configuration schema.

### Transformer model

The existing model is a configurable decoder-only Transformer with causal scaled-dot-product attention, pre-layer normalisation, a 4x GELU feed-forward network, learned positional embeddings, and tied token/output embeddings.

The proposed configuration (vocabulary 4,096; context 256; embedding 256; six layers; eight heads) is compatible with the current implementation.

Estimated parameter count: **5,853,184**. This is derived from the current module structure and must be checked against the actual instantiated model.

The model class docstring incorrectly says it predicts the next character. With BPE, it predicts the next token; update this wording.

### BPE tokenizer

The current trainer recomputes adjacent-pair counts over the entire token sequence for each merge and rebuilds the full sequence. Encoding also rescans the entire sequence for every merge. This is deterministic and easy to inspect, but will be expensive for larger corpora and a 3,840-merge target.

Tokenizer optimisation is a high-priority task. Preserve deterministic tie-breaking, serialization compatibility where practical, and exact UTF-8 round-trip tests. Benchmark before and after changes.

### Training loop

The current training script supports configurable model dimensions, AdamW, gradient clipping, separate validation text, and final checkpoint saving.

Gaps for the next experiment:
- No learning-rate warmup or decay scheduler.
- No resume-from-checkpoint workflow.
- No periodic checkpoint saving.
- Optimizer state is not saved.
- No explicit throughput or elapsed-time reporting.
- Evaluation switches the model back to training mode unconditionally rather than restoring its prior mode.
- The script's defaults and checkpoint metadata are still labelled AETHER 0.2.

These should be addressed before a long AETHER 0.5 run.

### Tests

Existing tests cover model forward/loss, causal masking, tied embeddings, generation, BPE round-trip, serialization, determinism, and invalid inputs. Add tests for any tokenizer optimisation and training-resume/checkpoint features.

## 3. Recommended implementation order

1. Correct stale model/version descriptions and establish a test baseline.
2. Optimise and benchmark BPE while preserving deterministic behaviour.
3. Add training infrastructure: warmup/cosine schedule, periodic and resumable checkpoints, optimizer/scheduler state, and run metadata.
4. Add explicit AETHER 0.5 configuration and verify the exact parameter count.
5. Add tests and run a short smoke test.
6. Only then assemble the larger corpus and begin longer training.

## 4. Scope and caution

The current code is a useful experimental baseline, not a production training stack. Do not increase dataset size or training duration until tokenisation speed, memory use, checkpoint recovery, and validation separation are verified.

No AETHER 0.5 model has been trained as part of this audit.
