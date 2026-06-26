"""
Train MiniGPT on MutualFund dataset.
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from model.model import GPTConfig, MiniGPT


# -------------------
# CONFIG
# -------------------

BATCH_SIZE = 16
BLOCK_SIZE = 512

MAX_ITERS = 5000
EVAL_INTERVAL = 250

LEARNING_RATE = 3e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

# -------------------
# LOAD DATA
# -------------------

train_data = np.memmap(
    "data/processed/train.bin",
    dtype=np.uint16,
    mode="r"
)

val_data = np.memmap(
    "data/processed/val.bin",
    dtype=np.uint16,
    mode="r"
)


def get_batch(split):
    data = train_data if split == "train" else val_data

    ix = torch.randint(
        len(data) - BLOCK_SIZE,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        torch.from_numpy(
            data[i:i + BLOCK_SIZE].astype(np.int64)
        )
        for i in ix
    ])

    y = torch.stack([
        torch.from_numpy(
            data[i + 1:i + BLOCK_SIZE + 1].astype(np.int64)
        )
        for i in ix
    ])

    return x.to(DEVICE), y.to(DEVICE)


# -------------------
# MODEL
# -------------------

config = GPTConfig(
    vocab_size=8000,
    block_size=512,
    n_embd=128,
    n_head=4,
    n_layer=2,
    dropout=0.3,
)

model = MiniGPT(config).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.1,
)

print(f"\nTraining on: {DEVICE}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


# -------------------
# EVAL
# -------------------

@torch.no_grad()
def estimate_loss():
    model.eval()

    losses = {}

    for split in ["train", "val"]:

        split_losses = []

        for _ in range(20):
            X, Y = get_batch(split)

            _, loss = model(X, Y)

            split_losses.append(loss.item())

        losses[split] = sum(split_losses) / len(split_losses)

    model.train()

    return losses


# -------------------
# LEARNING RATE SCHEDULE
# -------------------
import math

WARMUP_ITERS = 200
MIN_LR = 3e-5

def get_lr(it):
    # 1) Linear warmup
    if it < WARMUP_ITERS:
        return LEARNING_RATE * it / WARMUP_ITERS
    # 2) If it > MAX_ITERS, return min learning rate
    if it > MAX_ITERS:
        return MIN_LR
    # 3) Cosine decay
    decay_ratio = (it - WARMUP_ITERS) / (MAX_ITERS - WARMUP_ITERS)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return MIN_LR + coeff * (LEARNING_RATE - MIN_LR)

# -------------------
# TRAIN LOOP
# -------------------

best_val_loss = float('inf')
patience = 5
patience_counter = 0

for step in range(MAX_ITERS):
    # Set learning rate
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    xb, yb = get_batch("train")

    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    optimizer.step()

    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss()

        print(
            f"Step {step} | "
            f"Train Loss {losses['train']:.4f} | "
            f"Val Loss {losses['val']:.4f}"
        )

        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            patience_counter = 0
            torch.save(
                model.state_dict(),
                CHECKPOINT_DIR / "mutualfund_gpt.pt"
            )
            print(f"--> Saved new best checkpoint (Val Loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at step {step}!")
                break

print("\nTraining Complete")