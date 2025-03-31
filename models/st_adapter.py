import torch
from torch import nn

import math

DWCONV3D_DISABLE_CUDNN = True

class ST_Adapter(nn.Module):

    def __init__(self, in_channels, adapter_channels=384, kernel_size=(3, 1, 1)):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, adapter_channels)
        self.conv = nn.Conv3d(
            adapter_channels, adapter_channels,
            kernel_size=kernel_size,
            stride=(1, 1, 1),
            padding=tuple(x // 2 for x in kernel_size),
            groups=adapter_channels,
        )
        self.fc2 = nn.Linear(adapter_channels, in_channels)
        nn.init.constant_(self.conv.weight, 0.)
        nn.init.constant_(self.conv.bias, 0.)
        nn.init.constant_(self.fc1.bias, 0.)
        nn.init.constant_(self.fc2.bias, 0.)

    def forward(self, x, T):
        x_id = x # (B, TL + 1, C)
        x = x[:, 1:, :] # (B, TL, C)
        B, TL, C = x.size()
        L = TL // T
        assert TL % T == 0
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
        x_id[:, 1:, :] += x
        return x_id
