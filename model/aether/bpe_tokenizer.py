"""A deterministic byte-level BPE tokenizer for AETHER 0.5.

The initial vocabulary contains all 256 byte values. Training repeatedly merges
the most frequent adjacent token pair, making the tokenizer lossless for UTF-8
text while allowing common byte sequences to become single tokens.

NumPy accelerates pair counting and non-overlapping replacement while
preserving the original implementation's merge-selection semantics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BPETokenizer:
    """Byte-level BPE tokenizer with a serialisable, deterministic merge table."""

    token_bytes: list[bytes]
    merges: list[tuple[int, int]]

    def __post_init__(self) -> None:
        if len(self.token_bytes) < 256:
            raise ValueError("BPE vocabulary must contain all 256 byte tokens")
        if self.token_bytes[:256] != [bytes([value]) for value in range(256)]:
            raise ValueError("The first 256 BPE tokens must represent individual bytes")
        if len(self.token_bytes) != 256 + len(self.merges):
            raise ValueError("Each BPE merge must define exactly one vocabulary token")
        for index, (left, right) in enumerate(self.merges):
            new_id = 256 + index
            if not (0 <= left < new_id and 0 <= right < new_id):
                raise ValueError("BPE merges may only combine previously defined tokens")
            if self.token_bytes[new_id] != self.token_bytes[left] + self.token_bytes[right]:
                raise ValueError("BPE merge token bytes do not match its components")

    @classmethod
    def train(
        cls, text: str, num_merges: int = 256, min_frequency: int = 2
    ) -> "BPETokenizer":
        if not text:
            raise ValueError("Cannot train a tokenizer on empty text")
        if num_merges < 0:
            raise ValueError("num_merges cannot be negative")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2")

        sequence = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(
            np.int64
        )
        token_bytes = [bytes([value]) for value in range(256)]
        merges: list[tuple[int, int]] = []

        for _ in range(num_merges):
            if sequence.size < 2:
                break

            # Unique keys are returned in sorted order. Encoding a pair as
            # left * vocab_size + right therefore preserves the original
            # tie-break: highest frequency, then smallest left, then right.
            vocab_size = len(token_bytes)
            pair_keys = sequence[:-1] * vocab_size + sequence[1:]
            unique_keys, counts = np.unique(pair_keys, return_counts=True)

            highest_frequency = int(counts.max())
            if highest_frequency < min_frequency:
                break

            best_key = int(unique_keys[np.flatnonzero(counts == highest_frequency)[0]])
            left, right = divmod(best_key, vocab_size)

            # Find every occurrence of the selected pair. For left != right,
            # occurrences cannot overlap. For (x, x), choose the first match
            # in each contiguous run and then every other match, reproducing
            # the original greedy left-to-right non-overlapping replacement.
            matches = np.flatnonzero(
                (sequence[:-1] == left) & (sequence[1:] == right)
            )

            if left == right and matches.size > 1:
                run_starts = np.empty(matches.size, dtype=bool)
                run_starts[0] = True
                run_starts[1:] = np.diff(matches) > 1
                run_start_positions = np.maximum.accumulate(
                    np.where(run_starts, matches, 0)
                )
                matches = matches[
                    (matches - run_start_positions) % 2 == 0
                ]

            new_id = len(token_bytes)
            replaced = sequence.copy()
            replaced[matches] = new_id
            keep = np.ones(sequence.size, dtype=bool)
            keep[matches + 1] = False
            sequence = replaced[keep]

            token_bytes.append(token_bytes[left] + token_bytes[right])
            merges.append((left, right))

        return cls(token_bytes=token_bytes, merges=merges)

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes)

    def encode(self, text: str) -> list[int]:
        sequence = list(text.encode("utf-8"))
        for merge_index, (left, right) in enumerate(self.merges):
            new_id = 256 + merge_index
            updated: list[int] = []
            index = 0
            while index < len(sequence):
                if (
                    index + 1 < len(sequence)
                    and sequence[index] == left
                    and sequence[index + 1] == right
                ):
                    updated.append(new_id)
                    index += 2
                else:
                    updated.append(sequence[index])
                    index += 1
            sequence = updated
        return sequence

    def decode(self, token_ids: list[int]) -> str:
        pieces = []
        for token_id in token_ids:
            if not isinstance(token_id, int) or not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Invalid token ID: {token_id!r}")
            pieces.append(self.token_bytes[token_id])
        return b"".join(pieces).decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, list]:
        return {
            "token_bytes": [token.hex() for token in self.token_bytes],
            "merges": [[left, right] for left, right in self.merges],
        }

    @classmethod
    def from_dict(cls, values: dict[str, list]) -> "BPETokenizer":
        return cls(
            token_bytes=[bytes.fromhex(value) for value in values["token_bytes"]],
            merges=[(int(left), int(right)) for left, right in values["merges"]],
        )
