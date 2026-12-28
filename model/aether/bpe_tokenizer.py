"""A deterministic byte-level BPE tokenizer for AETHER 0.2.

The initial vocabulary contains all 256 byte values. Training repeatedly merges
the most frequent adjacent token pair, making the tokenizer lossless for UTF-8
text while allowing common character sequences to become single tokens.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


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
    def train(cls, text: str, num_merges: int = 256, min_frequency: int = 2) -> "BPETokenizer":
        if not text:
            raise ValueError("Cannot train a tokenizer on empty text")
        if num_merges < 0:
            raise ValueError("num_merges cannot be negative")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2")

        sequence = list(text.encode("utf-8"))
        token_bytes = [bytes([value]) for value in range(256)]
        merges: list[tuple[int, int]] = []

        for _ in range(num_merges):
            pair_counts = Counter(zip(sequence, sequence[1:]))
            if not pair_counts:
                break
            best_pair, frequency = max(
                pair_counts.items(), key=lambda item: (item[1], -item[0][0], -item[0][1])
            )
            if frequency < min_frequency:
                break

            left, right = best_pair
            new_id = len(token_bytes)
            merged_bytes = token_bytes[left] + token_bytes[right]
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
            token_bytes.append(merged_bytes)
            merges.append(best_pair)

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
        try:
            raw = b"".join(self.token_bytes[int(token_id)] for token_id in token_ids)
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError("Token IDs contain an unknown vocabulary index") from error
        return raw.decode("utf-8", errors="replace")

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
