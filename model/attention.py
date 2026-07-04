import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model   = d_model
        self.num_heads = num_heads
        self.head_dim  = d_model // num_heads
        self.dropout   = dropout  # float, passed directly to sdpa during training

        # One projection for each Q, K, V
        self.q_proj  = nn.Linear(d_model, d_model, bias=False)
        self.k_proj  = nn.Linear(d_model, d_model, bias=False)
        self.v_proj  = nn.Linear(d_model, d_model, bias=False)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def split_heads(self, x):
        """(B, T, d_model) → (B, num_heads, T, head_dim)"""
        B, T, _ = x.shape
        return (
            x.view(B, T, self.num_heads, self.head_dim)
             .transpose(1, 2)
        )

    def combine_heads(self, x):
        """(B, num_heads, T, head_dim) → (B, T, d_model)"""
        B, _, T, _ = x.shape
        return (
            x.transpose(1, 2)
             .contiguous()
             .view(B, T, self.d_model)
        )

    def forward(self, x):
        Q = self.split_heads(self.q_proj(x))   # (B, H, T, head_dim)
        K = self.split_heads(self.k_proj(x))
        V = self.split_heads(self.v_proj(x))

        # F.scaled_dot_product_attention:
        #   • is_causal=True builds the causal mask internally — no manual tril
        #   • fused into a single Metal kernel on MPS (no intermediate score tensor)
        #   • dropout only applied during training automatically
        context = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        return self.out_proj(self.combine_heads(context))
