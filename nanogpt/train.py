#!/usr/bin/env python3
from __future__ import annotations

import ast
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import GradScaler

from model import GPT, GPTConfig


config = {
    "out_dir": "out",
    "eval_interval": 200,
    "log_interval": 10,
    "eval_iters": 100,
    "eval_only": False,
    "always_save_checkpoint": False,
    "init_from": "scratch",
    "dataset": "data/shakespeare_char",
    "gradient_accumulation_steps": 1,
    "batch_size": 12,
    "block_size": 256,
    "n_layer": 6,
    "n_head": 6,
    "n_embd": 384,
    "dropout": 0.2,
    "bias": False,
    "learning_rate": 3e-4,
    "max_iters": 2000,
    "weight_decay": 1e-1,
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_clip": 1.0,
    "decay_lr": True,
    "warmup_iters": 100,
    "lr_decay_iters": 2000,
    "min_lr": 6e-5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "dtype": "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16",
    "compile": True,
    "seed": 1337,
}


def _parse_value(raw: str):
    try:
        return ast.literal_eval(raw)
    except Exception:
        return raw


def load_config_overrides() -> dict:
    import sys

    overrides: dict = {}
    args = sys.argv[1:]

    if args and not args[0].startswith("--"):
        config_path = Path(args[0])
        scope: dict = {}
        exec(config_path.read_text(encoding="utf-8"), {}, scope)
        for key, val in scope.items():
            if not key.startswith("_"):
                overrides[key] = val
        args = args[1:]

    for arg in args:
        if not arg.startswith("--"):
            raise ValueError(f"unexpected arg: {arg}")
        keyval = arg[2:].split("=", maxsplit=1)
        if len(keyval) != 2:
            raise ValueError(f"expected --key=value format: {arg}")
        key, raw = keyval
        if key not in config:
            raise KeyError(f"unknown config key: {key}")
        overrides[key] = _parse_value(raw)

    return overrides


def get_batch(split: str, train_data: np.memmap, val_data: np.memmap) -> tuple[torch.Tensor, torch.Tensor]:
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - cfg["block_size"], (cfg["batch_size"],))

    x = torch.stack(
        [torch.from_numpy((data[i : i + cfg["block_size"]]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy((data[i + 1 : i + 1 + cfg["block_size"]]).astype(np.int64)) for i in ix]
    )

    if device_type == "cuda":
        x = x.pin_memory().to(cfg["device"], non_blocking=True)
        y = y.pin_memory().to(cfg["device"], non_blocking=True)
    else:
        x = x.to(cfg["device"])
        y = y.to(cfg["device"])
    return x, y


@torch.no_grad()
def estimate_loss(model: GPT, train_data: np.memmap, val_data: np.memmap) -> dict[str, float]:
    out: dict[str, float] = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(cfg["eval_iters"])
        for k in range(cfg["eval_iters"]):
            x, y = get_batch(split, train_data, val_data)
            with autocast_context:
                _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("loss should not be None during eval")
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it: int) -> float:
    if it < cfg["warmup_iters"]:
        return cfg["learning_rate"] * it / max(1, cfg["warmup_iters"])
    if it > cfg["lr_decay_iters"]:
        return cfg["min_lr"]

    decay_ratio = (it - cfg["warmup_iters"]) / (cfg["lr_decay_iters"] - cfg["warmup_iters"])
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg["min_lr"] + coeff * (cfg["learning_rate"] - cfg["min_lr"])


def setup_data(dataset: str) -> tuple[np.memmap, np.memmap, int]:
    data_dir = Path(dataset)
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    meta_path = data_dir / "meta.pkl"

    if not train_bin.exists() or not val_bin.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Expected train.bin, val.bin, meta.pkl in {data_dir}. Run prepare.py first."
        )

    with meta_path.open("rb") as f:
        meta = pickle.load(f)

    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    return train_data, val_data, int(meta["vocab_size"])


def save_checkpoint(
    out_dir: Path,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    iter_num: int,
    best_val_loss: float,
    model_args: dict,
    cfg: dict,
) -> None:
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_args": model_args,
        "iter_num": iter_num,
        "best_val_loss": best_val_loss,
        "config": cfg,
    }
    torch.save(ckpt, out_dir / "ckpt.pt")


cfg = {**config, **load_config_overrides()}


torch.manual_seed(cfg["seed"])
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device_type = "cuda" if "cuda" in cfg["device"] else "cpu"
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[cfg["dtype"]]
autocast_context = (
    torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    if device_type != "cpu"
    else torch.amp.autocast(device_type="cpu", dtype=torch.float32, enabled=False)
)

train_data, val_data, vocab_size = setup_data(cfg["dataset"])
out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)

iter_num = 0
best_val_loss = 1e9

model_args = dict(
    n_layer=cfg["n_layer"],
    n_head=cfg["n_head"],
    n_embd=cfg["n_embd"],
    block_size=cfg["block_size"],
    bias=cfg["bias"],
    vocab_size=vocab_size,
    dropout=cfg["dropout"],
)

if cfg["init_from"] == "scratch":
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif cfg["init_from"] == "resume":
    ckpt_path = out_dir / "ckpt.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint to resume: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=cfg["device"])
    model_args = checkpoint["model_args"]
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    model.load_state_dict(checkpoint["model"])
    iter_num = int(checkpoint["iter_num"])
    best_val_loss = float(checkpoint["best_val_loss"])
else:
    raise ValueError("init_from must be one of: scratch, resume")

model.to(cfg["device"])

scaler = GradScaler(enabled=(cfg["dtype"] == "float16" and device_type == "cuda"))
optimizer = model.configure_optimizers(
    weight_decay=cfg["weight_decay"],
    learning_rate=cfg["learning_rate"],
    betas=(cfg["beta1"], cfg["beta2"]),
    device_type=device_type,
)

if cfg["init_from"] == "resume":
    optimizer.load_state_dict(checkpoint["optimizer"])

if cfg["compile"]:
    model = torch.compile(model)

print(f"Training on {cfg['device']} | vocab={vocab_size} | out_dir={out_dir}")

x, y = get_batch("train", train_data, val_data)
t0 = time.time()
local_iter_num = 0
running_mfu = -1.0

while True:
    lr = get_lr(iter_num) if cfg["decay_lr"] else cfg["learning_rate"]
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    if iter_num % cfg["eval_interval"] == 0:
        losses = estimate_loss(model, train_data, val_data)
        print(
            f"step {iter_num}: train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}, lr {lr:.6f}"
        )

        should_save = losses["val"] < best_val_loss or cfg["always_save_checkpoint"]
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
        if should_save:
            save_checkpoint(out_dir, model, optimizer, iter_num, best_val_loss, model_args, cfg)

    if iter_num == 0 and cfg["eval_only"]:
        break

    for _ in range(cfg["gradient_accumulation_steps"]):
        with autocast_context:
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("loss should not be None during train")
            loss = loss / cfg["gradient_accumulation_steps"]

        x, y = get_batch("train", train_data, val_data)
        scaler.scale(loss).backward()

    if cfg["grad_clip"] != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])

    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    t1 = time.time()
    dt = t1 - t0
    t0 = t1

    if iter_num % cfg["log_interval"] == 0:
        lossf = loss.item() * cfg["gradient_accumulation_steps"]
        if local_iter_num >= 5:
            mfu = min(1.0, (cfg["batch_size"] * cfg["block_size"] / max(1e-9, dt)) / 1e6)
            running_mfu = mfu if running_mfu < 0 else 0.9 * running_mfu + 0.1 * mfu
        print(
            f"iter {iter_num}: loss {lossf:.4f}, dt {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%"
        )

    iter_num += 1
    local_iter_num += 1

    if iter_num > cfg["max_iters"]:
        break
