import torch
import torch.nn as nn

class FNetBlock(nn.Module):
  def __init__(self):
    super().__init__()

  def forward(self, x):
    if x.dtype != torch.float32:
        orig_dtype = x.dtype
        x_float = x.to(torch.float32)
        x_float = torch.fft.fft(torch.fft.fft(x_float, dim=-1), dim=-2).real
        return x_float.to(orig_dtype)
    else:
        x = torch.fft.fft(torch.fft.fft(x, dim=-1), dim=-2).real
        return x
