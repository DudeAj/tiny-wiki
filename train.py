import torch
import torch.nn as nn
import tiktoken
from tqdm import tqdm

from config import *
from dataset.dataloader import create_dataloader
from dataset.dataset import WikiTextDataset
from model.gpt import GPT


def get_device():
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


def main():
    device = get_device()
    print(f"Using device: {device}")

    # ── Tokenizer & data ──────────────────────────────────────────────────────
    encoding   = tiktoken.get_encoding("cl100k_base")
    vocab_size = encoding.n_vocab

    tokens  = torch.load("./data/tokens.pt", weights_only=True)
    dataset = WikiTextDataset(tokens, BLOCK_SIZE)
    loader  = create_dataloader(
        dataset,
        BATCH_SIZE,
        pin_memory=False,
        num_workers=4,
    )

    total_steps = min(MAX_STEPS_PER_EPOCH, len(loader))
    total_train_steps = total_steps * EPOCHS
    print(f"Steps per epoch : {total_steps}  (full loader = {len(loader)})")
    print(f"Total steps     : {total_train_steps}  (~{total_train_steps/4.5/60:.0f} min on M3)")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = GPT(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters      : {total_params:,}")

    # ── Optimizer + cosine LR scheduler ──────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Cosine annealing decays LR from LEARNING_RATE → 0 over all training steps.
    # This squeezes more quality out of the same number of steps vs a flat LR.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_train_steps,
        eta_min=LEARNING_RATE / 10,
    )

    criterion = nn.CrossEntropyLoss()

    # ── Training loop ─────────────────────────────────────────────────────────
    model.train()
    global_step = 0

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        loader_iter = iter(loader)

        progress = tqdm(
            range(total_steps),
            desc=f"Epoch {epoch + 1}/{EPOCHS}",
            unit="batch",
            dynamic_ncols=True,
        )

        for step in progress:
            x, y = next(loader_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss   = criterion(logits.view(-1, vocab_size), y.view(-1))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            global_step  += 1
            epoch_loss   += loss.item()

            if (step + 1) % LOG_INTERVAL == 0 or step == total_steps - 1:
                avg = epoch_loss / (step + 1)
                lr  = scheduler.get_last_lr()[0]
                progress.set_postfix(
                    loss=f"{loss.item():.4f}",
                    avg=f"{avg:.4f}",
                    lr=f"{lr:.2e}",
                )

        avg_loss = epoch_loss / total_steps
        print(f"  → Epoch {epoch + 1} avg loss: {avg_loss:.4f}")

        if device.type == "mps":
            torch.mps.empty_cache()

    # ── Save ──────────────────────────────────────────────────────────────────
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(raw.state_dict(), CHECKPOINT_PATH)
    print(f"Saved → {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
