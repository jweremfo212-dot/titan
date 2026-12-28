# AETHER 0.5 — Development Specification

**Project:** AETHER Labs  
**Motto:** Beyond prediction, towards reasoning.  
**Status:** Approved development direction; implementation not yet started  
**Predecessor:** AETHER 0.2  
**Primary objective:** Build a stronger general-purpose foundation language model trained from random initialisation.

## 1. Product and research objective

AETHER 0.5 is intended to be a more capable small foundation language model. The immediate research priorities are general language modelling, contextual representation, text generation, and generalisation across documents and domains.

This release is not primarily an instruction-following assistant or a reasoning model. Instruction tuning, tool use, and dedicated reasoning research remain later-stage directions. No reasoning capability should be claimed without separate evaluations.

## 2. Proposed architecture

The initial target architecture is:

| Component | AETHER 0.2 baseline | AETHER 0.5 target |
|---|---:|---:|
| Approximate parameters | 908,032 | 5,853,184 |
| Token vocabulary | 768 | 4,096 |
| Context window | 128 tokens | 256 tokens |
| Embedding dimension | 128 | 256 |
| Transformer blocks | 4 | 6 |
| Attention heads | 4 | 8 |
| Tokenizer | Byte-level BPE | Byte-level BPE |
| Initialisation | Random | Random |

The AETHER 0.5 parameter estimate assumes the current implementation's decoder-only Transformer, four-times-width feed-forward layers, and tied token embedding/output weights. Verify the count programmatically after implementation. The 4,096-token vocabulary means 256 base byte tokens plus 3,840 learned merges.

These are design targets, not claims that the configuration is optimal. Keep the architecture fixed during initial baseline comparisons; change one major variable at a time.

## 3. Training data

The current AETHER 0.2 multi-book corpus is a useful pipeline experiment but is too narrow to represent general-purpose language.

Initial AETHER 0.5 data target: approximately 5–10 million training tokens, subject to data quality, licensing, storage, and available compute. Expand in stages rather than collecting low-quality volume.

Target source categories:
- General prose and high-quality fiction.
- Encyclopaedic and educational material.
- Science and mathematics explanations.
- Computer science and technical writing.
- Diverse non-fiction and explanatory text.
- Carefully selected conversational text where permitted.

Data requirements:
- Record source, author/publisher where available, licence, retrieval date, and preprocessing.
- Use only material the project has permission to use and check redistribution terms.
- Remove boilerplate, corrupted text, and obvious duplicates.
- Avoid private, sensitive, or secret information.
- Split validation by document/source, not by randomly mixing passages from the same document across splits.
- Fit the BPE tokenizer on training text only. Do not expose validation or test text to tokenizer fitting.
- Keep a separate final test set that is not used for training decisions where dataset size permits.

The initial 5–10 million-token target is a practical milestone, not a guarantee of sufficient coverage or model quality.

## 4. Training system

Planned improvements:
- AdamW optimiser.
- Learning-rate warm-up followed by cosine decay, with schedule parameters recorded.
- Gradient clipping.
- Periodic train and validation evaluation.
- Save checkpoints at defined intervals and preserve the best validation checkpoint.
- Resume training from a checkpoint, including optimiser and scheduler state where supported.
- Record configuration, seed, software versions, hardware, dataset manifest, token counts, elapsed time, and metrics.
- Keep checkpoints separate from source code and back them up outside temporary Colab storage.

Begin with a short smoke test and a 1,000-step pilot. Inspect loss curves, throughput, memory use, and generation before choosing a longer run. Determine the final training budget from measured compute availability and validation behaviour; do not assume a fixed step count in advance.

## 5. Evaluation

Evaluate the model on:
1. Training and held-out validation loss/perplexity.
2. Held-out documents and, where possible, held-out domains.
3. Controlled generation prompts using fixed decoding settings and multiple random seeds.
4. Fluency, grammaticality, coherence, repetition, and prompt relevance.
5. Domain-stratified next-token prediction.
6. Basic capability probes as exploratory diagnostics, not as proof of reasoning.

Perplexity is meaningful only with the tokenizer, evaluation corpus, and evaluation procedure recorded. Do not compare perplexity across different tokenizers or validation datasets as if it were a controlled comparison. Keep final test results separate from repeated model-selection decisions.

## 6. Scope boundaries

AETHER 0.5 remains a base language model:
- No claim of AGI, reliable reasoning, factual reliability, or instruction-following competence.
- No requirement for instruction tuning in this release.
- No requirement for tool use, retrieval, or a production serving stack.
- Do not increase model size or dataset size without checking training stability and available compute.
- Preserve the AETHER 0.2 baseline and its checkpoints for comparison.

## 7. Release gates

AETHER 0.5 is ready for a release candidate only when:
- The architecture and tokenizer pass automated tests.
- Training can start from random initialisation and complete reproducibly.
- Checkpoint saving and resumption are tested.
- Dataset provenance and split integrity are documented.
- Loss curves and evaluation results are recorded.
- Generation samples and known limitations are documented.
- The model's actual parameter count and compute requirements are reported.

## 8. Development sequence

1. Complete and record the AETHER 0.2 multi-book experiment.
2. Implement and test the AETHER 0.5 architecture and tokenizer configuration.
3. Improve the training loop with scheduling, checkpoint resumption, and experiment logging.
4. Build the documented multi-domain corpus and leakage-resistant splits.
5. Run a smoke test, then a controlled pilot.
6. Analyse results before deciding on the longer training budget.
7. Publish an experiment record with measured results and limitations.

**Principle:** AETHER 0.5 should be a measurable improvement in foundation language modelling, not merely a larger configuration or a stronger-sounding version label.
