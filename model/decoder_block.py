import torch.nn as nn

from model.attention import MultiHeadAttention
from model.feed_forward import FeedForward

class DecoderBlock(nn.Module):
    
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()

        self.attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )

        self.feed_forward = FeedForward(
            d_model=d_model,
            dropout=dropout
        )

        self.norm1 = nn.LayerNorm(d_model)

        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Attention

        attention_output = self.attention(x)

        x = self.norm1(
            x + self.dropout(attention_output)
        )

        feed_forward_output = self.feed_forward(x)

        x = self.norm2(
            x + self.dropout(feed_forward_output)
        )

        return x
    
