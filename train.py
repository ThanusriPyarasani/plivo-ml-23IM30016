"""Improved trainer for the 2,000-step LLM speedrun.

Improvements over baseline:
  - Trains BPE tokenizer on corpus first (vocab=512, ~2x compression for English,
    better for Hindi where each Devanagari char was 3 byte-tokens)
  - AdamW with decoupled weight decay (0.1 on weights, 0 on biases/norms)
  - Cosine LR schedule with linear warmup (200 steps)
  - Gradient clipping (max_norm=1.0) to prevent loss spikes
  - Larger batch (32) for smoother gradient estimates
  - Longer context (block_size=256) to leverage BPE compression

Usage (same as baseline):
  python train.py --data ../data/train_corpus.txt --steps 2000 --out ckpt.pt
"""
import argparse
import math
import os
import time

import torch

from model import GPT, Config
import tokenizer as tokenizer_mod

MAX_STEPS  = 2_000
MAX_PARAMS = 2_000_000


# ──────────────────────────────────────────────────────────────────────────────
# Data batch sampler
# ──────────────────────────────────────────────────────────────────────────────

def get_batch(ids, block, batch, device):
    """Sample a random batch of (input, target) sequences."""
    ix = torch.randint(len(ids) - block, (batch,))
    x  = torch.stack([ids[i    : i + block    ] for i in ix])
    y  = torch.stack([ids[i + 1: i + block + 1] for i in ix])
    return x.to(device), y.to(device)


# ──────────────────────────────────────────────────────────────────────────────
# Learning-rate schedule: linear warmup + cosine decay
# ──────────────────────────────────────────────────────────────────────────────

def get_lr(step, warmup, total, lr_max, lr_min):
    """Return learning rate for the current step."""
    if step < warmup:
        # Linear ramp-up from 0 to lr_max
        return lr_max * step / max(1, warmup)
    if step >= total:
        return lr_min
    # Cosine decay from lr_max to lr_min
    progress = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


# ──────────────────────────────────────────────────────────────────────────────
# Optimizer with param group separation
# ──────────────────────────────────────────────────────────────────────────────

def make_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    """AdamW: weight decay on 2-D+ weight matrices only (skip biases, norms)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay,    "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",       required=True)
    ap.add_argument("--steps",      type=int,   default=2000)
    ap.add_argument("--batch",      type=int,   default=32)
    ap.add_argument("--lr",         type=float, default=3e-3)
    ap.add_argument("--lr_min",     type=float, default=3e-4)
    ap.add_argument("--warmup",     type=int,   default=200)
    ap.add_argument("--wd",         type=float, default=0.1)
    ap.add_argument("--clip",       type=float, default=1.0)
    ap.add_argument("--seed",       type=int,   default=1337)
    ap.add_argument("--out",        default="ckpt.pt")
    ap.add_argument("--log_every",  type=int,   default=100)
    ap.add_argument("--vocab_size", type=int,   default=512,
                    help="BPE vocab size (256 falls back to ByteTokenizer)")
    args = ap.parse_args()

    assert args.steps <= MAX_STEPS, f"cap: max {MAX_STEPS} steps"
    torch.manual_seed(args.seed)
    device = "cpu"

    # ── 1. Load / train tokenizer ──────────────────────────────────────────────
    tok_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "tokenizer_data.json"
    )
    text = open(args.data, encoding="utf-8").read()

    if args.vocab_size > 256 and not os.path.exists(tok_file):
        print(f"\nTraining BPE tokenizer (vocab_size={args.vocab_size}) ...")
        t0_tok = time.time()
        merges, id2bytes = tokenizer_mod.train_bpe(text, args.vocab_size)
        tok = tokenizer_mod.BPETokenizer(merges, id2bytes)
        tok.save(tok_file)
        print(f"Tokenizer saved to {tok_file}  ({time.time() - t0_tok:.1f}s)\n")
    else:
        tok = tokenizer_mod.load()

    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    n_bytes = len(text.encode("utf-8"))
    print(
        f"corpus: {n_bytes:,} bytes -> {len(ids):,} tokens  "
        f"(vocab {tok.vocab_size}, "
        f"{n_bytes / len(ids):.2f} bytes/token)"
    )

    # ── 2. Build model ─────────────────────────────────────────────────────────
    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    model = GPT(cfg).to(device)
    n = model.n_params()
    print(
        f"model: {n:,} params  "
        f"({cfg.n_layer}L x {cfg.n_embd}d, "
        f"{cfg.n_head}H, block={cfg.block_size})"
    )
    assert n <= MAX_PARAMS, f"cap: max {MAX_PARAMS:,} params (got {n:,})"

    # ── 3. Optimizer ───────────────────────────────────────────────────────────
    opt = make_optimizer(model, lr=args.lr, weight_decay=args.wd)

    # ── 4. Training loop ────────────────────────────────────────────────────────
    model.train()
    t0 = time.time()
    losses = []

    for step in range(1, args.steps + 1):
        # Cosine LR with warmup
        lr = get_lr(step, args.warmup, args.steps, args.lr, args.lr_min)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = get_batch(ids, cfg.block_size, args.batch, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        losses.append(loss.item())

        if step % args.log_every == 0 or step == 1:
            recent = losses[-args.log_every:]
            avg    = sum(recent) / len(recent)
            elapsed = time.time() - t0
            print(
                f"step {step:5d}/{args.steps}  "
                f"loss {avg:.4f}  "
                f"lr {lr:.2e}  "
                f"({elapsed / step * 1000:.0f} ms/step, "
                f"eta {(args.steps - step) * elapsed / step:.0f}s)"
            )

    # ── 5. Save checkpoint ─────────────────────────────────────────────────────
    # Save all public Config attributes — evaluate.py reconstructs model from these
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                k: getattr(cfg, k)
                for k in dir(cfg)
                if not k.startswith("_") and not callable(getattr(cfg, k))
            },
            "steps": args.steps,
            "train_loss_curve": losses,
        },
        args.out,
    )
    total_time = time.time() - t0
    print(f"\nsaved {args.out}  ({total_time:.1f}s total)")
    print(f"final loss: {losses[-1]:.4f}  avg last 100: {sum(losses[-100:])/100:.4f}")


if __name__ == "__main__":
    main()
