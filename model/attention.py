import math
import torch 
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()

        assert d_model % num_heads ==0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model//num_heads

        # One projection for each Q, K and V
        self.q_proj = nn.Linear(d_model,d_model)
        self.k_proj = nn.Linear(d_model,d_model)
        self.v_proj = nn.Linear(d_model,d_model)

        # Output Projection 
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout =nn.Dropout(dropout)

    
    def split_heads(self, x):
        batch_size, seq_len, _ = x.shape
        x = x.view(
            batch_size, 
            seq_len,
            self.num_heads,
            self.head_dim
        )

        return x.transpose(1,2)
    
    def combine_heads(self, x):
        batch_size, _, seq_len, _ = x.shape
        x = x.transpose(1,2).contiguous()

        x= x.view(
            batch_size, 
            seq_len, 
            self.d_model
        )

        return x
    
    def forward(self,x):
        _, seq_len, _ = x.shape

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # Split into heads

        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # Compute Attention Scores

        scores = torch.matmul(
            Q,
            K.transpose(-2,-1)
        )

        scores = scores / math.sqrt(self.head_dim)

        # Casual Mask

        mask = torch.tril(
            torch.ones(
                seq_len,
                seq_len,
                device=x.device
            )
        )

        mask = mask.unsqueeze(0).unsqueeze(0)

        scores = scores.masked_fill(
            mask==0,
            float("-inf")
        )

        # Softmax

        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        # Weighted Sum 

        context = torch.matmul(
            attention,
            V
        )

        # Merge Heads 

        context = self.combine_heads(context)

        # Final Linear Projection 
        output = self.out_proj(context)

        return output

