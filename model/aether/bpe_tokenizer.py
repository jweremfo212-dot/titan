"""A deterministic byte-level BPE tokenizer for AETHER 0.5.

Training uses Numba-compiled pair counting and greedy replacement. The merge
selection and replacement rules match the original Python implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, types
from numba.typed import Dict


@njit
def _merge_once(
    sequence: np.ndarray, vocab_size: int, min_frequency: int
) -> tuple[np.ndarray, int, int, bool]:
    """Count pairs, select the deterministic winner, and greedily replace it."""
    counts = Dict.empty(
        key_type=types.int64,
        value_type=types.int64,
    )

    for index in range(sequence.size - 1):
        key = sequence[index] * vocab_size + sequence[index + 1]
        if key in counts:
            counts[key] += 1
        else:
            counts[key] = 1

    best_key = -1
    best_count = 0
    for key, count in counts.items():
        if count > best_count or (
            count == best_count and (best_key == -1 or key < best_key)
        ):
            best_key = key
            best_count = count

    if best_count < min_frequency:
        return sequence, -1, -1, False

    left = best_key // vocab_size
    right = best_key % vocab_size
    new_id = vocab_size

    output = np.empty(sequence.size, dtype=np.int64)
    read_index = 0
    write_index = 0

    # This scan deliberately uses the original greedy, left-to-right rule.
    # It also handles overlapping (x, x) pairs correctly.
    while read_index < sequence.size:
        if (
            read_index + 1 < sequence.size
            and sequence[read_index] == left
            and sequence[read_index + 1] == right
        ):
            output[write_index] = new_id
            read_index += 2
        else:
            output[write_index] = sequence[read_index]
            read_index += 1
        write_index += 1

    return output[:write_index], left, right, True


@njit
def _encode_bytes(data: np.ndarray, merges: np.ndarray) -> np.ndarray:
    """Apply learned BPE merges with reusable buffers and reference semantics."""
    source = data.astype(np.int64)
    target = np.empty(source.size, dtype=np.int64)
    length = source.size

    for merge_index in range(merges.shape[0]):
        left = merges[merge_index, 0]
        right = merges[merge_index, 1]
        new_id = 256 + merge_index

        read_index = 0
        write_index = 0

        while read_index < length:
            if (
                read_index + 1 < length
                and source[read_index] == left
                and source[read_index + 1] == right
            ):
                target[write_index] = new_id
                read_index += 2
            else:
                target[write_index] = source[read_index]
                read_index += 1
            write_index += 1

        length = write_index
        temporary = source
        source = target
        target = temporary

    return source[:length]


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

            sequence, left, right, changed = _merge_once(
                sequence, len(token_bytes), min_frequency
            )
            if not changed:
                break

            left = int(left)
            right = int(right)
            token_bytes.append(token_bytes[left] + token_bytes[right])
            merges.append((left, right))

        return cls(token_bytes=token_bytes, merges=merges)

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes)

    def encode(self, text: str) -> list[int]:
        data = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        if not self.merges:
            return data.astype(np.int64).tolist()

        merge_array = np.asarray(self.merges, dtype=np.int64)
        return _encode_bytes(data, merge_array).tolist()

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
