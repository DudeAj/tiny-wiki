from datasets import load_dataset
import tiktoken
import torch
import os

CACHE_DIR = "./data/cache"

os.makedirs(CACHE_DIR, exist_ok=True)

print("Downloading WikiText-2...")

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1",
    cache_dir=CACHE_DIR
)

print("Cleaning dataset...")

text = "\n".join(
    row["text"]
    for row in dataset["train"]
    if row["text"].strip()
)

print("Tokenizing...")

encoding = tiktoken.get_encoding("cl100k_base")

tokens = encoding.encode(text)

tokens = torch.tensor(tokens, dtype=torch.long)

print(f"Total Tokens: {len(tokens):,}")

torch.save(tokens, "./data/tokens.pt")

print("Saved to data/tokens.pt")