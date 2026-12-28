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


def _reference_train(text: str, num_merges: int, min_frequency: int = 2):
    """Original straightforward algorithm, retained as a correctness oracle."""
    from collections import Counter

    sequence = list(text.encode("utf-8"))
    token_bytes = [bytes([value]) for value in range(256)]
    merges = []

    for _ in range(num_merges):
        pair_counts = Counter(zip(sequence, sequence[1:]))
        if not pair_counts:
            break
        best_pair, frequency = max(
            pair_counts.items(),
            key=lambda item: (item[1], -item[0][0], -item[0][1]),
        )
        if frequency < min_frequency:
            break

        left, right = best_pair
        new_id = len(token_bytes)
        updated = []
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
        token_bytes.append(token_bytes[left] + token_bytes[right])
        merges.append(best_pair)

    return token_bytes, merges


@pytest.mark.parametrize(
    "text",
    [
        "aaaaaaaaaaaaaaaaaaaa",
        "abababababababababab",
        "abcabcabcabc xyzxyzxyz",
        "the quick brown fox jumps over the lazy dog " * 8,
        "café — 東京 🌍 café — 東京 🌍",
        "aabbaaabbbbaaaabbbb",
    ],
)
def test_numba_training_matches_original_merge_sequence(text: str) -> None:
    expected_tokens, expected_merges = _reference_train(text, 80)
    actual = BPETokenizer.train(text, num_merges=80)

    assert actual.token_bytes == expected_tokens
    assert actual.merges == expected_merges
    assert actual.decode(actual.encode(text)) == text


def test_numba_training_matches_original_on_deterministic_random_text() -> None:
    import random
    import string

    rng = random.Random(20261228)
    alphabet = string.ascii_lowercase + "     café東京"
    for _ in range(20):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(20, 300)))
        expected_tokens, expected_merges = _reference_train(text, 60)
        actual = BPETokenizer.train(text, num_merges=60)
        assert actual.token_bytes == expected_tokens
        assert actual.merges == expected_merges


def _reference_encode(text: str, merges: list[tuple[int, int]]) -> list[int]:
    """Original Python encoder retained as an exact equivalence oracle."""
    sequence = list(text.encode("utf-8"))
    for merge_index, (left, right) in enumerate(merges):
        new_id = 256 + merge_index
        updated = []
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


def test_linked_encoding_matches_reference_on_edge_cases() -> None:
    texts = [
        "",
        "a",
        "aaaaaaaaaaaaaaaaaaaa",
        "abababababababababab",
        "abcabcabcabc xyzxyzxyz",
        "café — 東京 🌍",
        "the quick brown fox " * 20,
        "aabbaaabbbbaaaabbbb",
    ]
    for text in texts:
        tokenizer = BPETokenizer.train(text or "fallback", num_merges=80)
        assert tokenizer.encode(text) == _reference_encode(text, tokenizer.merges)


def test_linked_encoding_matches_reference_on_deterministic_random_text() -> None:
    import random
    import string

    rng = random.Random(20261228)
    alphabet = string.ascii_lowercase + "     café東京"
    for _ in range(30):
        training_text = "".join(
            rng.choice(alphabet) for _ in range(rng.randint(40, 300))
        )
        tokenizer = BPETokenizer.train(training_text, num_merges=60)
        text = "".join(
            rng.choice(alphabet) for _ in range(rng.randint(0, 800))
        )
        assert tokenizer.encode(text) == _reference_encode(text, tokenizer.merges)


def test_linked_encoding_handles_empty_text_and_no_merges() -> None:
    tokenizer = BPETokenizer.train("abc", num_merges=0)
    assert tokenizer.encode("") == []
    assert tokenizer.encode("café") == list("café".encode("utf-8"))


def test_linked_encoding_preserves_full_corpus_round_trip() -> None:
    # A moderately large repeated corpus catches position/link maintenance bugs
    # without making the regular unit suite excessively expensive.
    text = ("The quick brown fox jumps over the lazy dog. " * 2_000)
    tokenizer = BPETokenizer.train(text, num_merges=80)
    encoded = tokenizer.encode(text)
    assert tokenizer.decode(encoded) == text
    assert encoded == _reference_encode(text, tokenizer.merges)
