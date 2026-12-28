import pytest
import torch

from aether.config import ModelConfig
from aether.model import AetherLanguageModel
from aether.tokenizer import CharacterTokenizer


def test_tokenizer_round_trip() -> None:
    tokenizer = CharacterTokenizer.from_text("hello world")
    assert tokenizer.decode(tokenizer.encode("hello world")) == "hello world"


def test_tokenizer_rejects_unknown_character() -> None:
    tokenizer = CharacterTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="outside the vocabulary"):
        tokenizer.encode("abcd")


def test_model_forward_and_loss() -> None:
    config = ModelConfig(vocab_size=16, block_size=8, n_embd=16, n_layer=2, n_head=4)
    model = AetherLanguageModel(config)
    tokens = torch.randint(0, 16, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, 16)
    assert loss is not None and torch.isfinite(loss)


def test_causal_attention_cannot_see_future_tokens() -> None:
    torch.manual_seed(7)
    config = ModelConfig(
        vocab_size=16, block_size=8, n_embd=16, n_layer=2, n_head=4, dropout=0.0
    )
    model = AetherLanguageModel(config).eval()
    original = torch.tensor([[1, 2, 3, 4, 5]])
    changed_future = torch.tensor([[1, 2, 3, 9, 10]])

    original_logits, _ = model(original)
    changed_logits, _ = model(changed_future)

    # Altering positions 3 and 4 must not change predictions at positions 0–2.
    torch.testing.assert_close(original_logits[:, :3], changed_logits[:, :3])


def test_token_embedding_and_output_head_are_tied() -> None:
    config = ModelConfig(vocab_size=12, block_size=8, n_embd=16, n_layer=1, n_head=4)
    model = AetherLanguageModel(config)
    assert model.token_embedding.weight.data_ptr() == model.language_head.weight.data_ptr()


def test_model_rejects_mismatched_targets() -> None:
    config = ModelConfig(vocab_size=12, block_size=8, n_embd=16, n_layer=1, n_head=4)
    model = AetherLanguageModel(config)
    tokens = torch.randint(0, 12, (2, 5))
    with pytest.raises(ValueError, match="same shape"):
        model(tokens, torch.randint(0, 12, (2, 4)))


def test_generation_extends_sequence() -> None:
    config = ModelConfig(vocab_size=12, block_size=8, n_embd=16, n_layer=1, n_head=4)
    model = AetherLanguageModel(config)
    prompt = torch.randint(0, 12, (1, 4))
    generated = model.generate(prompt, max_new_tokens=3, temperature=1.0)
    assert generated.shape == (1, 7)


def test_generation_rejects_empty_prompt() -> None:
    config = ModelConfig(vocab_size=12, block_size=8, n_embd=16, n_layer=1, n_head=4)
    model = AetherLanguageModel(config)
    with pytest.raises(ValueError, match="non-empty"):
        model.generate(torch.empty((1, 0), dtype=torch.long), max_new_tokens=1)
