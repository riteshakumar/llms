#!/usr/bin/env python3
from __future__ import annotations

import pickle
import urllib.request
from pathlib import Path

import numpy as np

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main() -> int:
    data_dir = Path(__file__).resolve().parent
    input_path = data_dir / "input.txt"

    if not input_path.exists():
        print(f"Downloading dataset to {input_path}...")
        urllib.request.urlretrieve(DATA_URL, input_path)

    text = input_path.read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    vocab_size = len(chars)

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}

    def encode(s: str) -> list[int]:
        return [stoi[c] for c in s]

    n = len(text)
    train_ids = encode(text[: int(n * 0.9)])
    val_ids = encode(text[int(n * 0.9) :])

    train_ids_np = np.array(train_ids, dtype=np.uint16)
    val_ids_np = np.array(val_ids, dtype=np.uint16)

    (data_dir / "train.bin").write_bytes(train_ids_np.tobytes())
    (data_dir / "val.bin").write_bytes(val_ids_np.tobytes())

    meta = {
        "vocab_size": vocab_size,
        "stoi": stoi,
        "itos": itos,
    }
    with (data_dir / "meta.pkl").open("wb") as f:
        pickle.dump(meta, f)

    print(f"vocab size: {vocab_size}")
    print(f"train has {len(train_ids)} tokens")
    print(f"val has {len(val_ids)} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
