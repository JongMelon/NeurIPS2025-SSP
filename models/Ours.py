import torch
import torch.nn as nn

class PromptAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=8)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        # x shape: [B, T, D]
        x = x.permute(1, 0, 2)
        attn_output, _ = self.attention(x, x, x)

        attn_output = attn_output.permute(1, 0, 2)

        scaled_output = attn_output * self.scale
        return scaled_output
