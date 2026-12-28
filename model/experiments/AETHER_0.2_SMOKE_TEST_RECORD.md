# AETHER-0.2-Base — 100-Step Smoke-Test Record

**Project:** AETHER Labs  
**Motto:** Beyond prediction, towards reasoning.  
**Experiment date:** 2026-12-28  
**Branch:** `aether-0.2`  
**Status:** Completed; training pipeline and checkpoint save verified.

## 1. Purpose

This short run verifies that the AETHER 0.2 byte-level BPE tokenizer, decoder-only Transformer, GPU training path, validation loop, and checkpoint-saving path work together. It is an engineering smoke test, not a final model-quality experiment.

## 2. Model configuration

| Component | Setting |
|---|---:|
| Architecture | Decoder-only Transformer |
| Initialisation | Random |
| Tokenizer | Byte-level BPE |
| BPE merge count | 512 |
| Vocabulary size | 768 |
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Context length | 128 |
| Dropout | 0.1 |
| Batch size | 32 |
| Optimiser | AdamW |
| Learning rate | 3e-4 |
| Gradient clipping | 1.0 |
| Validation split | 10% |
| Random seed | 1337 |
| Requested training steps | 100 |
| Evaluation interval | 25 |
| Evaluation batches per split | 10 |

The model contained **908,032 parameters**.

## 3. Dataset

- **Work:** *Alice's Adventures in Wonderland*, Lewis Carroll.
- **Source:** Project Gutenberg, https://www.gutenberg.org/files/11/11-0.txt
- **Preparation:** Project Gutenberg header and footer removed; text saved as UTF-8.
- **Characters:** 144,599.
- **UTF-8 bytes:** 151,094.
- **Encoded tokens:** 56,651.
- **Tokens per character:** 0.392.
- **Validation fraction:** 10%.

For the BPE training run, tokenizer merges were fitted on the training portion only. Validation text did not contribute to learning the merge vocabulary.

This is a small, single-book corpus. Results should not be interpreted as general language-model performance.

## 4. BPE tokenizer benchmark

A separate tokenizer benchmark used the first 40,000 characters as tokenizer-training text and the following 10,000 characters as held-out evaluation text.

| Measurement | Result |
|---|---:|
| BPE merges requested | 512 |
| Vocabulary size | 768 |
| Held-out evaluation characters | 10,000 |
| Held-out evaluation tokens | 4,037 |
| Tokens per character | 0.4037 |
| Token reduction versus UTF-8 byte-token baseline | 61.26% |
| Tokenizer training time | 5.54 seconds |
| Exact encode/decode round-trip | Passed |

The token-reduction figure describes sequence-length reduction relative to one token per UTF-8 byte. It is not a measurement of compressed file size.

## 5. Compute environment

- **Platform:** Google Colab.
- **GPU:** NVIDIA Tesla T4.
- **PyTorch:** 2.14.1+cu130.
- **CUDA:** Available; the trainer selected `cuda`.

## 6. Training results

| Step | Training loss | Validation loss | Validation perplexity |
|---:|---:|---:|---:|
| 0 | 6.6597 | 6.6620 | 782.12 |
| 25 | 6.0860 | 6.0583 | 427.65 |
| 50 | 5.8914 | 5.8523 | 348.03 |
| 75 | 5.6965 | 5.6769 | 292.06 |
| 99 | 5.4178 | 5.4230 | 226.56 |

Both training and validation losses decreased throughout the observed checkpoints. Their close final values are encouraging, but 100 steps are insufficient to establish generalisation or rule out later overfitting.

The trainer saved:

`checkpoints/aether-0.2-base.pt`

The checkpoint was verified as saved in the active Colab runtime. Its preservation outside that temporary runtime has not been verified.

**Logging detail:** The trainer evaluates at the start of each selected loop iteration. Therefore, the step-99 logged evaluation occurs before the optimiser update performed during iteration 99; the saved checkpoint includes that final update.

## 7. Generation assessment

The checkpoint loaded and generated a 300-token continuation from:

`Alice was beginning to`

Qualitative inspection found:
- recognisable English words and punctuation;
- occasional fragments resembling English syntax;
- many malformed or nonsensical word sequences;
- repetition and weak sentence-level coherence.

The sample demonstrates that loading and autoregressive generation work. It does not demonstrate reliable language generation, factual knowledge, instruction following, or reasoning.

## 8. Conclusions

**Verified:**
- BPE tokenizer training and exact round-trip reconstruction on held-out text.
- GPU selection and model training for 100 steps.
- Decreasing training and validation losses during this short run.
- Checkpoint saving and subsequent text generation.

**Not established:**
- That AETHER 0.2 is better than AETHER 0.1.
- That the model has learned robust language understanding.
- That it can reason or follow instructions.
- That 1,000 steps or the current configuration are optimal.

Raw loss values from AETHER 0.1 and AETHER 0.2 should not be compared directly because their tokenisation schemes differ.

## 9. Next experiment

Run the controlled 1,000-step AETHER 0.2 baseline described in `AETHER_0.2_BASELINE_PROTOCOL.md`. Keep the architecture, tokenizer settings, dataset, seed, and optimiser settings fixed. Record validation metrics and a generated sample. Preserve the 100-step smoke-test checkpoint separately before starting, because the default output path would otherwise overwrite it.
