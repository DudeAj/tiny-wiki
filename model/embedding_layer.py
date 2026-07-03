import torch.nn as nn

from model.embedding import InputEmbedding
from model.position_embedding import PositionalEmbedding

class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, block_size, d_model):
        super().__init__()

        self.token_embedding = InputEmbedding(vocab_size=vocab_size, d_model=d_model)

        self.positional_embedding = PositionalEmbedding(
            block_size,
            d_model
        )

    def forward(self,x):
        token = self.token_embedding(x)
        position = self.positional_embedding(x)
        return token + position
