import torch
import torch.nn as nn
import tiktoken

from config import *
from dataset.dataloader import create_dataloader
from dataset.dataset import WikiTextDataset
from model.gpt import GPT


CHECKPOINT_PATH = "gpt.pth"


def get_device():
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


def main():
    encoding = tiktoken.get_encoding("cl100k_base")
    vocab_size = encoding.n_vocab

    tokens = torch.load("./data/tokens.pt")
    dataset = WikiTextDataset(tokens, BLOCK_SIZE)
    loader = create_dataloader(dataset, BATCH_SIZE)

    device = get_device()
    model = GPT(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    criterion = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        for step, (x, y) in enumerate(loader, start=1):
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(
                logits.view(-1, vocab_size),
                y.view(-1),
            )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if step % 100 == 0 or step == len(loader):
                print(
                    f"epoch {epoch + 1}/{EPOCHS} "
                    f"step {step}/{len(loader)} "
                    f"loss {loss.item():.4f}"
                )

        avg_loss = epoch_loss / len(loader)
        print(f"epoch {epoch + 1} average loss {avg_loss:.4f}")

    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Model saved successfully to {CHECKPOINT_PATH}.")


if __name__ == "__main__":
    main()
