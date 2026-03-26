# nanoGPT-style (PyTorch)

A compact `nanoGPT`-inspired training stack with a configurable training loop and memmapped token datasets.

## Structure

- `model.py`: GPT architecture with causal attention, optional Flash Attention path, and text generation.
- `train.py`: configurable training script (config file + `--key=value` overrides), cosine LR decay, grad accumulation, checkpointing.
- `sample.py`: load `ckpt.pt` and generate completions.
- `config/train_shakespeare_char.py`: quickstart config preset.
- `data/shakespeare_char/prepare.py`: tiny Shakespeare char-level dataset preparation.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy
```

## Quickstart

1. Prepare dataset:

```bash
python3 data/shakespeare_char/prepare.py
```

2. Train:

```bash
python3 train.py config/train_shakespeare_char.py
```

3. Sample:

```bash
python3 sample.py --out_dir=out-shakespeare-char --start="ROMEO:"
```

## Overrides

You can override any config value:

```bash
python3 train.py config/train_shakespeare_char.py --device='cpu' --compile=False --max_iters=1000
```

## Notes

- This implementation focuses on readability and portability over distributed-scale training.
- `init_from` currently supports `scratch` and `resume`.
