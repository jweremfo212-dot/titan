import torch

from aether.config import ModelConfig
from aether.model import AetherLanguageModel
from aether.tokenizer import CharacterTokenizer


def test_tokenizer_round_trip() -> None:
    tokenizer = CharacterTokenizer.from_text("hello world")
    assert tokenizer.decode(tokenizer.encode("hello world")) == "hello world"


def test_tokenizer_rejects_unknown_character() -> None:
    tokenizer = CharacterTokenizer.from_text("abc")
    try:
        tokenizer.encode("abcd")
    except ValueError as error:
        assert "outside the vocabulary" in str(error)
    else:
        raise AssertionError("Expected unknown character to be rejected")


def test_model_forward_and_loss() -> None:
    config = ModelConfig(vocab_size=16, block_size=8, n_embd=16, n_layer=2, n_head=4)
    model = AetherLanguageModel(config)
    tokens = torch.randint(0, 16, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, 16)
    assert loss is not None and torch.isfinite(loss)


def test_generation_extends_sequence() -> None:
    config = ModelConfig(vocab_size=12, block_size=8, n_embd=16, n_layer=1, n_head=4)
    model = AetherLanguageModel(config)
    prompt = torch.randint(0, 12, (1, 4))
    generated = model.generate(prompt, max_new_tokens=3, temperature=1.0)
    assert generated.shape == (1, 7)
