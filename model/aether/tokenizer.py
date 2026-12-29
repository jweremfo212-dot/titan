"""A deterministic character-level tokenizer for the first AETHER experiment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CharacterTokenizer:
    """Map each character in a fixed vocabulary to an integer ID."""

    vocabulary: list[str]

    def __post_init__(self) -> None:
        if len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("Vocabulary characters must be unique")
        self.stoi = {character: index for index, character in enumerate(self.vocabulary)}
        self.itos = {index: character for character, index in self.stoi.items()}

    @classmethod
    def from_text(cls, text: str) -> "CharacterTokenizer":
        if not text:
            raise ValueError("Cannot build a tokenizer from empty text")
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            preview = "".join(unknown[:10])
            raise ValueError(f"Text contains characters outside the vocabulary: {preview!r}")
        return [self.stoi[character] for character in text]

    def decode(self, token_ids: list[int]) -> str:
        try:
            return "".join(self.itos[int(token_id)] for token_id in token_ids)
        except KeyError as error:
            raise ValueError(f"Unknown token ID: {error.args[0]}") from error

    def to_dict(self) -> dict[str, list[str]]:
        return {"vocabulary": self.vocabulary}

    @classmethod
    def from_dict(cls, values: dict[str, list[str]]) -> "CharacterTokenizer":
        return cls(vocabulary=values["vocabulary"])
