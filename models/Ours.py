import torch
import torch.nn as nn

import math

DWCONV3D_DISABLE_CUDNN = True

class Inner_Prompt(nn.Module):

    def __init__(self, in_channels, hidden_channels=384, kernel_size=(1, 1, 1)):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.conv = nn.Conv3d(
            hidden_channels, hidden_channels,
            kernel_size=kernel_size,
            stride=(1, 1, 1),
            padding=tuple(x // 2 for x in kernel_size),
            groups=hidden_channels,
        )
        self.fc2 = nn.Linear(hidden_channels, in_channels)
        nn.init.constant_(self.conv.weight, 0.)
        nn.init.constant_(self.conv.bias, 0.)
        nn.init.constant_(self.fc1.bias, 0.)
        nn.init.constant_(self.fc2.bias, 0.)

    def forward(self, x):
        B, T, L, C = x.size()

        TL = T * L

        Ca = self.conv.in_channels

        H = W = round(math.sqrt(L))
        assert L == H * W

        x = self.fc1(x)
        x = x.view(B, T, H, W, Ca).permute(0, 4, 1, 2, 3).contiguous() # (B, Ca, T, H, W)

        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = cudnn_enabled and DWCONV3D_DISABLE_CUDNN
        x = self.conv(x)
        torch.backends.cudnn.enabled = cudnn_enabled

        x = x.permute(0, 2, 3, 4, 1).contiguous().view(B, TL, Ca) # (B T H W Ca) -> (B TL Ca)
        x = self.fc2(x)

        # B T L C
        x = x.reshape(B, T, L, C).contiguous()

        return x


class PromptAttention(nn.Module):
    def __init__(self, dim, hidden_dim=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.down_proj = nn.Linear(dim, self.hidden_dim)
        self.attention = nn.MultiheadAttention(embed_dim=self.hidden_dim, num_heads=8)
        self.up_proj = nn.Linear(self.hidden_dim, dim)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        x = self.down_proj(x)
        x = x.permute(1, 0, 2) # [T, B, D]

        attn_output, _ = self.attention(x, x, x)

        attn_output = attn_output.permute(1, 0, 2)
        attn_output = self.up_proj(attn_output)

        scaled_output = attn_output * self.scale
        return scaled_output

