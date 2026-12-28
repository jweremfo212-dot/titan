# AETHER 0.2 — Multi-Book Dataset Experiment Protocol

**Project:** AETHER Labs  
**Branch:** aether-0.2  
**Status:** Protocol prepared; dataset generation and training not yet run.

## 1. Research question

Does replacing a single-book corpus with several literary sources improve AETHER 0.2's held-out next-token prediction and generated-text behaviour?

This experiment changes the dataset and validation design. Keep model architecture and optimiser settings fixed to the previous 1,000-step baseline wherever possible.

## 2. Dataset design

The preparation script downloads five Project Gutenberg plain-text editions.

| Split | Work | Author | Ebook ID |
|---|---|---|---:|
| Training | Alice's Adventures in Wonderland | Lewis Carroll | 11 |
| Training | Pride and Prejudice | Jane Austen | 1342 |
| Training | Frankenstein | Mary Shelley | 84 |
| Training | Moby-Dick; or, The Whale | Herman Melville | 2701 |
| Validation | The Adventures of Sherlock Holmes | Arthur Conan Doyle | 1661 |

The validation work is held out at the document level. The BPE tokenizer is trained only on the training corpus. This avoids direct validation-text leakage into the merge table.

This is still a small, historically skewed English-literature corpus. It is not a representative modern-English dataset and cannot establish general-purpose language ability.

## 3. Preparation

From the model directory, run:

    python data/prepare_corpus.py

The script creates data/train.txt, data/validation.txt and data/DATASET_SOURCES.md. It removes Project Gutenberg's standard header and footer and records the source pages and corpus sizes.

## 4. Training configuration

Use the previous baseline settings:

| Setting | Value |
|---|---:|
| Tokenizer | Byte-level BPE |
| BPE merges | 512 |
| Minimum pair frequency | 2 |
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Context length | 128 |
| Batch size | 32 |
| Dropout | 0.1 |
| Optimiser | AdamW |
| Learning rate | 3e-4 |
| Gradient clipping | 1.0 |
| Random seed | 1337 |
| Training steps | 1,000 |
| Evaluation interval | 100 |
| Evaluation batches per split | 20 |

Run:

    python -m aether.train \
      --data data/train.txt \
      --val-data data/validation.txt \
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
      --seed 1337 \
      --output checkpoints/aether-0.2-multibook-1000steps.pt

## 5. Interpretation

- Record training and validation corpus sizes separately.
- Record vocabulary size, token counts, parameter count and all loss values.
- The held-out validation work differs in author and book from the training set. This tests transfer across books within the same broad historical-literature domain, not generalisation to modern text.
- Do not directly compare perplexity as a clean measure of improvement if the evaluation text or tokenisation differs from the earlier Alice-only experiment.
- A lower loss is not evidence of reasoning.
- Compare generated text using the same prompts, sampling settings and qualitative criteria, while acknowledging that sampling is stochastic.

## 6. Rights and provenance

Project Gutenberg marks the listed editions as public domain in the United States. Copyright status may differ outside the United States. The preparation script records source URLs; check applicable local law and preserve Project Gutenberg notices and licence conditions when redistributing source texts.

## 7. Status

No dataset has yet been downloaded by this protocol, and no multi-book training run has yet been completed. Record actual results only after running the preparation and training commands.
