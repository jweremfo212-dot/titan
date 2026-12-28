# AETHER 0.5 — Development Specification

**Model family:** AETHER  
**Release target:** AETHER-0.5-Base  
**Development branch:** `aether-0.5`  
**Status:** Specification approved for implementation; training has not started.  
**Primary objective:** Build a stronger general-purpose foundation language model through controlled, reproducible experiments.

## 1. Project objective

AETHER 0.5 is a research and learning milestone. It will remain a decoder-only, autoregressive Transformer trained from random initialisation. Its objective is to model diverse text more effectively than AETHER 0.2.

AETHER 0.5 is not specified as an assistant, instruction-following model, reasoning model, or competitor to large commercial language models. Those capabilities must not be claimed without separate training and evaluation evidence.

## 2. Proposed architecture

| Component | AETHER 0.2 | AETHER 0.5 target |
|---|---:|---:|
| Vocabulary | 768 | 4,096 |
| Context length | 128 tokens | 256 tokens |
| Embedding dimension | 128 | 256 |
| Transformer layers | 4 | 6 |
| Attention heads | 4 | 8 |
| Parameters | 908,032 | approximately 5,853,184 |
| Initialisation | Random | Random |

The parameter estimate assumes the existing implementation's tied token embeddings, learned positional embeddings, QKV attention projection, 4x feed-forward expansion, biases, and layer normalisation. It must be verified against the implemented model before training.

The vocabulary target means 256 byte-level base tokens plus 3,840 learned BPE merges. The BPE implementation must be benchmarked and, if necessary, optimised before fitting this vocabulary on a much larger corpus.

## 3. Dataset strategy

The dataset should target approximately **5–10 million training tokens** for the first substantial experiment. This is a target, not a claim about the current dataset.

Build a diverse, quality-controlled text corpus across:
- General prose and edited reference material.
- Educational explanations and textbooks where licensing permits.
- Science and mathematics.
- Computer science and technical documentation.
- Fiction and non-fiction.

Requirements:
- Record each source, URL, access date, and licence or public-domain status.
- Prefer public-domain, openly licensed, or explicitly permitted material.
- Remove boilerplate, navigation text, corrupted pages, and obvious extraction artefacts.
- Deduplicate documents and near-duplicates where practical.
- Split by document/source before tokenizer fitting and training.
- Keep a genuinely held-out evaluation set; do not use it to fit BPE merges or tune training.

The initial corpus should not be described as representative of all human language. Document its domain coverage and known biases.

## 4. Tokenizer

- Byte-level BPE.
- Target vocabulary: 4,096.
- Fit only on training documents.
- Verify exact encode/decode round-trip.
- Measure tokens per character and tokenisation time on representative samples.
- Benchmark memory and runtime before processing the full corpus.

The current BPE implementation uses repeated scans and may become a major bottleneck at this scale. Profile it before increasing corpus size. Any optimisation must preserve deterministic merge ordering and round-trip correctness.

## 5. Training plan

Keep the architecture and dataset fixed during each controlled comparison. Record all settings.

Initial target configuration:
- Optimiser: AdamW.
- Batch size: 32, subject to measured GPU memory.
- Context length: 256.
- Learning rate: initial peak of 3e-4, subject to a short pilot.
- Warmup followed by cosine learning-rate decay.
- Gradient clipping: 1.0.
- Fixed, recorded random seed.
- Periodic train and validation loss evaluation.
- Save checkpoints at intervals and at completion.
- Support resuming from a checkpoint.
- Log elapsed time, tokens processed, throughput, peak memory where available, and configuration.

Begin with a short smoke test (for example, 100–200 steps). Inspect loss, memory use, and checkpoint reload before launching the longer run. A 5,000-step run is the initial experimental target, not a promise that it will fit a particular free-Colab session. Adjust only after measuring the pilot and available compute.

## 6. Evaluation

Evaluate the model on:
1. Training and held-out validation loss.
2. Held-out documents from sources not used in training.
3. Separate domain slices, such as prose, educational text, science, and technical writing, where data permits.
4. Generated samples using fixed prompts and documented decoding settings.
5. Repetition, malformed tokens, sentence coherence, and continuation quality.
6. Tokenisation efficiency and inference speed.

Perplexity comparisons are valid only when the tokenizer, evaluation text, and evaluation procedure are compatible. Results on a literary validation set do not establish broad general-purpose performance.

Next-token loss and perplexity measure language-modelling performance. They do not, by themselves, measure factual accuracy, instruction following, reasoning, or intelligence.

## 7. Engineering acceptance criteria

Before calling the first AETHER 0.5 training run successful:
- All unit tests pass.
- BPE round-trip and determinism tests pass.
- Model parameter count matches the recorded estimate.
- A forward pass and loss computation complete without shape or numerical errors.
- A short training run shows finite losses.
- Checkpoint save, reload, and generation work.
- Training/validation separation and tokenizer-fit separation are verified.
- Experiment configuration and dataset manifest are committed.

## 8. Scope boundaries

AETHER 0.5-Base will not include instruction tuning, preference optimisation, retrieval, tools, multimodal inputs, or a specialised reasoning-training stage. These are separate research directions and should not be mixed into the foundation-model baseline.

## 9. Experiment discipline

Change one major variable at a time where possible. Preserve prior checkpoints and experiment records. Report unsuccessful runs and limitations as carefully as successful results.

**Current status:** This document defines the target. Implementation, benchmarking, dataset assembly, and training remain future work.
