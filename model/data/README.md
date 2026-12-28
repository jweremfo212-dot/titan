# AETHER training data

## Reproducible multi-book corpus

Run:

    python prepare_corpus.py

The script downloads four Project Gutenberg books for training and reserves a fifth complete book for validation:

- Training: Alice's Adventures in Wonderland, Pride and Prejudice, Frankenstein, and Moby-Dick.
- Validation: The Adventures of Sherlock Holmes.

It writes:

- train.txt
- validation.txt
- DATASET_SOURCES.md

The held-out validation book is not used to train the model or fit the BPE merge table. This is a document-level split, which is more informative than taking the final 10% of one concatenated text file.

Train with:

    python -m aether.train --data data/train.txt --val-data data/validation.txt --tokenizer bpe

Keep the generated source manifest with experiment records. Project Gutenberg identifies these editions as public domain in the United States; copyright rules differ by country. Check local law before redistribution or use where required.

Do not commit private, confidential or personal data.
