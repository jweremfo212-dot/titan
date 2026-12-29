"""Training entry point for AETHER 0.2."""

from __future__ import annotations
import argparse
import math
import random
from pathlib import Path
import torch
from .bpe_tokenizer import BPETokenizer
from .config import ModelConfig
from .model import AetherLanguageModel
from .tokenizer import CharacterTokenizer

def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    if data.numel() <= block_size + 1:
        raise ValueError("Each data split must contain at least block_size + 2 tokens")
    starts = torch.randint(0, data.numel() - block_size - 1, (batch_size,))
    x = torch.stack([data[start : start + block_size] for start in starts])
    y = torch.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, eval_iters, device):
    model.eval()
    results = {}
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
    parser = argparse.ArgumentParser(description="Train AETHER 0.2 from random initialisation.")
    parser.add_argument("--data", type=Path, default=Path("data/input.txt"))
    parser.add_argument("--val-data", type=Path, default=None,
                        help="Optional separate validation text file; BPE is fitted on --data only.")
    parser.add_argument("--tokenizer", choices=("bpe", "character"), default="bpe")
    parser.add_argument("--bpe-merges", type=int, default=512)
    parser.add_argument("--bpe-min-frequency", type=int, default=2)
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
    parser.add_argument("--output", type=Path, default=Path("checkpoints/aether-0.2-base.pt"))
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    positive = (args.steps, args.batch_size, args.eval_interval, args.eval_iters,
                args.block_size, args.n_embd, args.n_layer, args.n_head)
    if any(value < 1 for value in positive):
        raise SystemExit("steps, batch-size, eval settings, model dimensions and block-size must be positive")
    if args.bpe_merges < 0 or args.bpe_min_frequency < 2:
        raise SystemExit("bpe-merges must be non-negative and bpe-min-frequency must be at least 2")
    if args.n_embd % args.n_head != 0:
        raise SystemExit("n-embd must be divisible by n-head")
    if not 0.0 < args.val_fraction < 1.0:
        raise SystemExit("val-fraction must be between 0 and 1")
    if args.val_data is not None and args.tokenizer != "bpe":
        raise SystemExit("--val-data currently requires --tokenizer bpe")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.data.is_file():
        raise SystemExit(f"Dataset not found: {args.data}. Add a UTF-8 text corpus or pass --data PATH.")
    train_text = args.data.read_text(encoding="utf-8")
    if not train_text.strip():
        raise SystemExit("Training dataset is empty.")

    separate_validation = args.val_data is not None
    if separate_validation:
        if not args.val_data.is_file():
            raise SystemExit(f"Validation dataset not found: {args.val_data}.")
        val_text = args.val_data.read_text(encoding="utf-8")
        if not val_text.strip():
            raise SystemExit("Validation dataset is empty.")
    else:
        val_text = train_text

    if args.tokenizer == "bpe":
        if separate_validation:
            # Fit tokenizer on training books only; held-out validation text is unseen.
            tokenizer = BPETokenizer.train(train_text, num_merges=args.bpe_merges,
                                           min_frequency=args.bpe_min_frequency)
            train_tokens = tokenizer.encode(train_text)
            val_tokens = tokenizer.encode(val_text)
            encoded = torch.tensor(train_tokens + val_tokens, dtype=torch.long)
            split_index = len(train_tokens)
        else:
            # Preserve the original contiguous-split behaviour for previous experiments.
            train_char_end = int(len(train_text) * (1.0 - args.val_fraction))
            tokenizer = BPETokenizer.train(train_text[:train_char_end],
                                           num_merges=args.bpe_merges,
                                           min_frequency=args.bpe_min_frequency)
            train_tokens = tokenizer.encode(train_text[:train_char_end])
            val_tokens = tokenizer.encode(train_text[train_char_end:])
            encoded = torch.tensor(train_tokens + val_tokens, dtype=torch.long)
            split_index = len(train_tokens)
    else:
        tokenizer = CharacterTokenizer.from_text(train_text)
        encoded = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
        split_index = int(len(encoded) * (1.0 - args.val_fraction))
        train_tokens = encoded[:split_index].tolist()
        val_tokens = encoded[split_index:].tolist()

    train_data, val_data = encoded[:split_index], encoded[split_index:]
    if len(train_data) <= args.block_size + 1 or len(val_data) <= args.block_size + 1:
        raise SystemExit("Tokenised data split is too small. Use more text or reduce --block-size.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=args.block_size,
                         n_embd=args.n_embd, n_layer=args.n_layer,
                         n_head=args.n_head, dropout=args.dropout)
    model = AetherLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    total_text_bytes = len(train_text.encode("utf-8")) + (
        len(val_text.encode("utf-8")) if separate_validation else 0)
    total_characters = len(train_text) + (len(val_text) if separate_validation else 0)

    print(f"Device: {device}")
    print(f"Tokenizer: {args.tokenizer} | Vocabulary: {tokenizer.vocab_size:,}")
    print(f"UTF-8 bytes: {total_text_bytes:,} | Characters: {total_characters:,} | Tokens: {len(encoded):,}")
    print(f"Training tokens: {len(train_data):,} | Validation tokens: {len(val_data):,}")
    print(f"Tokens per character: {len(encoded) / max(total_characters, 1):.3f}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training steps: {args.steps}")
    if separate_validation:
        print(f"Training source: {args.data} | Held-out validation source: {args.val_data}")

    for step in range(args.steps):
        if step % args.eval_interval == 0 or step == args.steps - 1:
            losses = estimate_loss(model, train_data, val_data, args.batch_size,
                                   args.block_size, args.eval_iters, device)
            print(f"step {step:5d} | train loss {losses['train']:.4f} "
                  f"| val loss {losses['val']:.4f} "
                  f"| val perplexity {math.exp(min(losses['val'], 20)):.2f}")
        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_type = "bpe" if args.tokenizer == "bpe" else "character"
    torch.save({
        "model_config": config.to_dict(),
        "tokenizer_type": tokenizer_type,
        "tokenizer": tokenizer.to_dict(),
        "model_state_dict": model.cpu().state_dict(),
        "training": {
            "model_version": "AETHER-0.2" if tokenizer_type == "bpe" else "AETHER-0.1-compatible",
            "tokenizer_type": tokenizer_type,
            "bpe_merges": len(tokenizer.merges) if tokenizer_type == "bpe" else None,
            "steps": args.steps,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "dataset_path": str(args.data),
            "validation_dataset_path": str(args.val_data) if separate_validation else None,
            "dataset_utf8_bytes": total_text_bytes,
            "dataset_characters": total_characters,
            "dataset_tokens": len(encoded),
            "training_tokens": len(train_data),
            "validation_tokens": len(val_data),
            "separate_validation_source": separate_validation,
        },
    }, args.output)
    print(f"Saved checkpoint: {args.output}")

if __name__ == "__main__":
    main()
