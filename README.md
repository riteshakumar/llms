# LLMs Workspace

This directory contains lightweight, educational language model implementations.

## Current Implementations

1. `minigpt` ([details](./minigpt/README.md))
   - Minimal decoder-only GPT implementation in PyTorch.
   - Includes `train.py` and `sample.py` for character-level modeling.
2. `nanogpt` ([details](./nanogpt/README.md))
   - `nanoGPT`-style training stack with config-driven training.
   - Includes dataset prep, checkpointing, and sampling flow.

## Future Implementations (Planned)

1. Fine-tuning pipeline
   - Add a simple supervised fine-tuning path on custom text data.
2. Token-level evaluation suite
   - Add perplexity/eval scripts to compare runs across implementations.
3. Parameter-efficient tuning examples
   - Add LoRA/adapter-style experiments for low-cost adaptation.
4. Additional architecture variants
   - Add at least one non-decoder-only baseline (for example, encoder-only or encoder-decoder).

## Goal

Keep this folder as a side-by-side reference for learning, experimenting, and comparing LLM training approaches.
