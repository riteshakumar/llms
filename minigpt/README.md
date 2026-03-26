# miniGPT-style (PyTorch)

A compact decoder-only transformer implementation inspired by [karpathy/minGPT](https://github.com/karpathy/minGPT).

## What's included

- `mingpt.py`: GPT model, transformer blocks, causal self-attention, generation helper.
- `train.py`: character-level training script on a plain text file.
- `sample.py`: load checkpoint and generate text from a prompt.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch
```

## Train

```bash
python3 train.py \
  --input data/input.txt \
  --out-dir out \
  --batch-size 64 \
  --block-size 128 \
  --max-iters 2000 \
  --n-layer 6 \
  --n-head 6 \
  --n-embd 384
```

This writes:

- `out/model.pt` (checkpoint + vocab)
- `out/sample.txt` (quick generation preview)
- `out/meta.json`

## Sample

```bash
python3 sample.py \
  --checkpoint out/model.pt \
  --prompt "ROMEO:" \
  --max-new-tokens 300 \
  --temperature 0.9 \
  --top-k 40
```

## Notes

- This is intentionally minimal and educational, not optimized for scale.
- Training quality depends heavily on data size and model hyperparameters.
