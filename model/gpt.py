import torch 
import torch.nn as nn

from model.embedding import InputEmbedding
from model.position_embedding import PositionalEmbedding

from model.decoder_block import DecoderBlock

class GPT(nn.Module):
    def __init__(
            self,
            vocab_size,
            block_size,
            d_model,
            num_heads,
            num_layers,
            dropout
            ):
        
        super().__init__()

        #Token Embedding 
        self.token_embedding = InputEmbedding(
            vocab_size=vocab_size,
            d_model=d_model
        )

        # Position Embedding

        self.position_embedding = PositionalEmbedding(
            block_size, 
            d_model
        )

        # Transformer Blocks 
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    d_model,
                    num_heads,
                    dropout
                )
                for _ in range(num_layers)
            ]
        )

        # Final LayerNorm
        self.norm = nn.LayerNorm(d_model)

        # Language Modeling Head

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

    def forward(self, x):
        token = self.token_embedding(x)

        position = self.position_embedding(x)

        x = token + position

        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)

        logits = self.lm_head(x)

        return logits
