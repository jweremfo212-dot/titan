import pytest

from aether.bpe_tokenizer import BPETokenizer


def test_bpe_round_trip_preserves_ascii_and_unicode() -> None:
    text = "Hello, world! café — 東京 🌍"
    tokenizer = BPETokenizer.train(text, num_merges=40)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_bpe_merges_repeated_sequences() -> None:
    text = "abababababab"
    tokenizer = BPETokenizer.train(text, num_merges=2)
    assert tokenizer.vocab_size > 256
    assert len(tokenizer.encode(text)) < len(text.encode("utf-8"))
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_bpe_serialization_round_trip() -> None:
    text = "the quick brown fox"
    tokenizer = BPETokenizer.train(text, num_merges=20)
    restored = BPETokenizer.from_dict(tokenizer.to_dict())
    assert restored.encode(text) == tokenizer.encode(text)
    assert restored.decode(restored.encode(text)) == text


def test_bpe_is_deterministic() -> None:
    first = BPETokenizer.train("abcabcabc xyzxyz", num_merges=12)
    second = BPETokenizer.train("abcabcabc xyzxyz", num_merges=12)
    assert first.to_dict() == second.to_dict()


def test_bpe_rejects_empty_training_text() -> None:
    with pytest.raises(ValueError, match="empty text"):
        BPETokenizer.train("")


def test_bpe_rejects_invalid_merge_count() -> None:
    with pytest.raises(ValueError, match="num_merges"):
        BPETokenizer.train("hello", num_merges=-1)


def test_bpe_decode_rejects_negative_and_out_of_range_ids() -> None:
    tokenizer = BPETokenizer.train("abababab", num_merges=4)
    with pytest.raises(ValueError, match="Invalid token ID"):
        tokenizer.decode([-1])
    with pytest.raises(ValueError, match="Invalid token ID"):
        tokenizer.decode([tokenizer.vocab_size])
