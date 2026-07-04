import os
import torch
import tiktoken
from datasets import load_dataset

CACHE_DIR  = "./data/cache"
OUTPUT_PATH = "./data/tokens.pt"

os.makedirs(CACHE_DIR, exist_ok=True)

# ── Download ──────────────────────────────────────────────────────────────────
print("Downloading WikiText-2...")
dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1",
    cache_dir=CACHE_DIR,
)

# ── Clean ─────────────────────────────────────────────────────────────────────
print("Cleaning dataset...")
# Join all non-empty training lines into one big string
text = "\n".join(
    row["text"]
    for row in dataset["train"]
    if row["text"].strip()
)

# ── Tokenize ──────────────────────────────────────────────────────────────────
# tiktoken releases the GIL, so multiple threads give a real speedup
print("Tokenizing...")
encoding = tiktoken.get_encoding("cl100k_base")

# Chunk the text and encode in parallel across all P-cores on the M3
CHUNK_SIZE = 100_000   # characters per chunk

chunks = [text[i : i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE)]
print(f"  {len(chunks)} chunks × {CHUNK_SIZE:,} chars")

# encode_ordinary skips special tokens — safe for plain text, slightly faster
token_ids = encoding.encode_ordinary_batch(chunks, num_threads=os.cpu_count())

# Flatten list-of-lists → single 1-D tensor
flat = [tok for chunk_toks in token_ids for tok in chunk_toks]
tokens = torch.tensor(flat, dtype=torch.long)

print(f"Total tokens: {len(tokens):,}")

# ── Save ──────────────────────────────────────────────────────────────────────
torch.save(tokens, OUTPUT_PATH)
print(f"Saved to {OUTPUT_PATH}")
