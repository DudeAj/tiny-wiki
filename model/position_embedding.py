import torch 
import torch.nn as nn

class PositionalEmbedding(nn.Module):

    def __init__(self, block_size, d_model):
        super().__init__()

        self.position_embedding = nn.Embedding(
            num_embeddings=block_size,
            embedding_dim=d_model
        )

    def forward(self,x):

        batch_size, seq_len = x.shape

        positions = torch.arange(
            seq_len, 
            device=x.device
        )

        return self.position_embedding(positions)