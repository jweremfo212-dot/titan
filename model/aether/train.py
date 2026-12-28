"""Training entry point for AETHER 0.1."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch

from .config import ModelConfig
from .model import AetherLanguageModel
from .tokenizer import CharacterTokenizer


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if data.numel() <= block_size + 1:
        raise ValueError("Each data split must contain at least block_size + 2 tokens")
    starts = torch.randint(0, data.numel() - block_size - 1, (batch_size,))
    x = torch.stack([data[start : start + block_size] for start in starts])
    y = torch.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: AetherLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    for split_name, split in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(split, batch_size, block_size, device)
            _, loss = model(x, y)
            assert loss is not None
            losses.append(loss.item())
        results[split_name] = sum(losses) / len(losses)
    model.train()
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AETHER 0.1 from random initialisation.")
    parser.add_argument("--data", type=Path, default=Path("data/input.txt"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/aether-0.1-base.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.eval_interval < 1 or args.eval_iters < 1:
        raise SystemExit("steps, batch-size, eval-interval and eval-iters must be positive")
    if not 0.0 < args.val_fraction < 1.0:
        raise SystemExit("val-fraction must be between 0 and 1")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.data.is_file():
        raise SystemExit(
            f"Dataset not found: {args.data}. Add a UTF-8 text corpus or pass --data PATH."
        )
    text = args.data.read_text(encoding="utf-8")
    tokenizer = CharacterTokenizer.from_text(text)
    encoded = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    split_index = int(len(encoded) * (1.0 - args.val_fraction))
    train_data, val_data = encoded[:split_index], encoded[split_index:]
    if len(train_data) <= args.block_size + 1 or len(val_data) <= args.block_size + 1:
        raise SystemExit(
            "Dataset is too small for this block size and validation fraction. "
            "Use more text, reduce --block-size, or adjust --val-fraction."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
    )
    model = AetherLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"Device: {device}")
    print(f"Characters: {len(encoded):,} | Vocabulary: {tokenizer.vocab_size}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training steps: {args.steps}")

    for step in range(args.steps):
        if step % args.eval_interval == 0 or step == args.steps - 1:
            losses = estimate_loss(
                model, train_data, val_data, args.batch_size, args.block_size,
                args.eval_iters, device
            )
            print(
                f"step {step:5d} | train loss {losses['train']:.4f} "
                f"| val loss {losses['val']:.4f} "
                f"| val perplexity {math.exp(min(losses['val'], 20)):.2f}"
            )

        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": config.to_dict(),
            "tokenizer": tokenizer.to_dict(),
            "model_state_dict": model.cpu().state_dict(),
            "training": {
                "steps": args.steps,
                "seed": args.seed,
                "learning_rate": args.learning_rate,
                "dataset_path": str(args.data),
            },
        },
        args.output,
    )
    print(f"Saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()
