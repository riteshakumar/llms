#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from mingpt import GPT, GPTConfig


def build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[c] for c in text]


def decode(tokens: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[t] for t in tokens)


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: str,
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(data, block_size, batch_size, device)
            _, loss = model(xb, yb)
            if loss is None:
                raise RuntimeError("expected a loss value during eval")
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a tiny minGPT-style character model")
    parser.add_argument("--input", type=str, required=True, help="Path to training text file")
    parser.add_argument("--out-dir", type=str, default="out", help="Directory for checkpoints")

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)

    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--sample-tokens", type=int, default=300)
    parser.add_argument("--sample-prompt", type=str, default="\n")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    text = Path(args.input).read_text(encoding="utf-8")
    stoi, itos = build_vocab(text)

    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data = data[split:]

    config = GPTConfig(
        vocab_size=len(stoi),
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(args.device)
    optimizer = model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.learning_rate,
        betas=(0.9, 0.95),
    )

    print(
        f"vocab={len(stoi)} params={sum(p.numel() for p in model.parameters()):,} device={args.device}"
    )

    for step in range(args.max_iters + 1):
        if step % args.eval_interval == 0:
            losses = estimate_loss(
                model=model,
                train_data=train_data,
                val_data=val_data,
                block_size=args.block_size,
                batch_size=args.batch_size,
                eval_iters=args.eval_iters,
                device=args.device,
            )
            print(
                f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}"
            )

        xb, yb = get_batch(train_data, args.block_size, args.batch_size, args.device)
        _, loss = model(xb, yb)
        if loss is None:
            raise RuntimeError("expected a loss value during training")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "model": model.state_dict(),
        "config": vars(config),
        "stoi": stoi,
        "itos": {str(k): v for k, v in itos.items()},
    }
    ckpt_path = out_dir / "model.pt"
    torch.save(ckpt, ckpt_path)

    prompt_ids = encode(args.sample_prompt, stoi)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
    generated = model.generate(x, max_new_tokens=args.sample_tokens)
    sample = decode(generated[0].tolist(), itos)

    sample_path = out_dir / "sample.txt"
    sample_path.write_text(sample, encoding="utf-8")

    meta = {
        "input": str(Path(args.input).resolve()),
        "checkpoint": str(ckpt_path.resolve()),
        "sample": str(sample_path.resolve()),
        "vocab_size": len(stoi),
        "config": vars(config),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved sample:     {sample_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
