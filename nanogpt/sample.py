#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import torch

from model import GPT, GPTConfig


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description="Sample text from a nanoGPT-style checkpoint")
    parser.add_argument("--out_dir", type=str, default="out")
    parser.add_argument("--start", type=str, default="\n")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    ckpt_path = out_dir / "ckpt.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=args.device)
    gptconf = GPTConfig(**checkpoint["model_args"])
    model = GPT(gptconf)
    model.load_state_dict(checkpoint["model"])
    model.to(args.device)
    model.eval()

    data_dir = Path(checkpoint["config"]["dataset"])
    meta_path = data_dir / "meta.pkl"
    if not meta_path.exists():
        raise FileNotFoundError(f"missing meta: {meta_path}")

    with meta_path.open("rb") as f:
        meta = pickle.load(f)

    stoi: dict[str, int] = meta["stoi"]
    itos: dict[int, str] = meta["itos"]

    prompt = args.start
    if prompt.startswith("FILE:"):
        prompt = Path(prompt[5:]).read_text(encoding="utf-8")

    x = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=args.device)

    for _ in range(args.num_samples):
        y = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        out = "".join(itos[int(i)] for i in y[0].tolist())
        print(out)
        print("-" * 40)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
