"""Generate text from an AETHER checkpoint (0.1 character or 0.2 BPE)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .bpe_tokenizer import BPETokenizer
from .config import ModelConfig
from .model import AetherLanguageModel
from .tokenizer import CharacterTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample from an AETHER checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default=" ")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    if args.tokens < 0:
        raise SystemExit("--tokens must be non-negative")
    if args.temperature <= 0:
        raise SystemExit("--temperature must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(checkpoint["model_config"])

    # AETHER 0.1 checkpoints predate tokenizer_type, so preserve their format.
    tokenizer_type = checkpoint.get("tokenizer_type", "character")
    if tokenizer_type == "bpe":
        tokenizer = BPETokenizer.from_dict(checkpoint["tokenizer"])
    elif tokenizer_type == "character":
        tokenizer = CharacterTokenizer.from_dict(checkpoint["tokenizer"])
    else:
        raise SystemExit(f"Unsupported checkpoint tokenizer type: {tokenizer_type}")

    model = AetherLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prompt = args.prompt
    if not prompt:
        prompt = " " if tokenizer_type == "bpe" else tokenizer.vocabulary[0]
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise SystemExit("The prompt produced no token IDs; provide a non-empty prompt.")

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(
        input_ids,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
    )
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
