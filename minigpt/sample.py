#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch

from mingpt import GPT, GPTConfig


def decode(tokens: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[t] for t in tokens)


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[c] for c in text]


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample text from a trained minGPT-style checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)

    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(args.device)
    model.eval()

    stoi: dict[str, int] = ckpt["stoi"]
    raw_itos: dict[str, str] = ckpt["itos"]
    itos = {int(k): v for k, v in raw_itos.items()}

    prompt_ids = encode(args.prompt, stoi)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
    y = model.generate(
        x,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(decode(y[0].tolist(), itos))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
