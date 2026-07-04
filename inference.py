import torch
import tiktoken

from config import *
from model.gpt import GPT


def get_device():
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


def top_k_filter(logits, top_k):
    """Zero out all logits below the top-k threshold."""
    if top_k is None or top_k <= 0:
        return logits
    values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
    cutoff = values[:, -1].unsqueeze(-1)
    return logits.masked_fill(logits < cutoff, float("-inf"))


# ── Load model once at module level ──────────────────────────────────────────
device     = get_device()
encoding   = tiktoken.get_encoding("cl100k_base")
vocab_size = encoding.n_vocab

model = GPT(
    vocab_size=vocab_size,
    block_size=BLOCK_SIZE,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    dropout=0.0,          # no dropout at inference time
).to(device)

# weights_only=True silences the PyTorch 2.x security warning
model.load_state_dict(
    torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
)
model.eval()
print(f"Model loaded on {device}")


# ── Generation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def generate(prompt, max_new_tokens=100, temperature=0.8, top_k=40):
    tokens = encoding.encode(prompt)
    x = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(max_new_tokens):
        # crop to the last BLOCK_SIZE tokens (the model's context window)
        x_cond = x[:, -BLOCK_SIZE:]

        logits = model(x_cond)[:, -1, :]   # (1, vocab_size) — last position only

        if temperature <= 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            logits = top_k_filter(logits, top_k)
            probs  = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        x = torch.cat((x, next_token), dim=1)

    return encoding.decode(x[0].tolist())


if __name__ == "__main__":
    prompt = "The history of"
    print(f"\nPrompt: {prompt!r}\n")
    result = generate(prompt, max_new_tokens=100, temperature=0.8, top_k=40)
    print(result)
