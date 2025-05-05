import torch
import torch.nn as nn

import math

import torch.nn.functional as F
from einops import rearrange

from causal_conv1d import causal_conv1d_fn

from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, mamba_inner_fn, mamba_inner_fn_no_out_proj

DWCONV3D_DISABLE_CUDNN = True


class InterPrompt(nn.Module):
    def __init__(self, in_channels, spatial_size, out_channels=576):
        super().__init__()
        self.spatial_size = spatial_size

        self.convs = nn.Conv3d(in_channels, in_channels, kernel_size=(1, spatial_size, spatial_size), groups=in_channels)

        self.heads = nn.Linear(in_channels, out_channels)

        nn.init.constant_(self.convs.weight, 0.)
        nn.init.constant_(self.convs.bias, 0.)
        nn.init.constant_(self.heads.weight, 0.)
        nn.init.constant_(self.heads.bias, 0.)


    def forward(self, x):
        B, D, T, H, W = x.shape

        assert H == W == self.spatial_size, f"Spatial size should be {self.spatial_size}, but got {H} and {W}."

        x_conv = self.convs(x) # B, D, T, 1, 1
        x_conv = x_conv.permute(0, 2, 3, 4, 1).reshape(B, T, D)
        output = self.heads(x_conv) # B, T, out_channels

        return output


class Inner_Prompt(nn.Module):

    def __init__(self, in_channels, hidden_channels=384, kernel_size=(1, 1, 1), spatial_size=14):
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

        self.inter = InterPrompt(in_channels=hidden_channels, spatial_size=spatial_size, out_channels=in_channels)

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
        x = self.conv(x) # (B, Ca, T, H, W)
        inter_prompt = self.inter(x)
        torch.backends.cudnn.enabled = cudnn_enabled

        x = x.permute(0, 2, 3, 4, 1).contiguous().view(B, TL, Ca) # (B T H W Ca) -> (B TL Ca)
        x = self.fc2(x)

        # B T L C
        x = x.reshape(B, T, L, C).contiguous()

        return x, inter_prompt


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


def forward_ours_bi(self, hidden_states, forward_prompt, backward_prompt, inference_params=None, T=1, ours_num=3):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        batch, seqlen, dim = hidden_states.shape

        conv_state, ssm_state = None, None
        if inference_params is not None:
            conv_state, ssm_state = self._get_states_from_cache(inference_params, batch)
            if inference_params.seqlen_offset > 0:
                # The states are updated inplace
                out, _, _ = self.step(hidden_states, conv_state, ssm_state)
                return out

        cls_token = hidden_states[:, 0 : 1, :]  # (B, 1, D)
        hidden_states = rearrange(hidden_states[:, 1 : , :], "b (t n) d -> b t n d", t=T)  # (B, T, N, D)
        h_f = torch.cat([backward_prompt, hidden_states, forward_prompt], dim=2)  # (B, T, N + 2 * ours_num, D)
        h_b = torch.cat([backward_prompt, hidden_states, forward_prompt], dim=2)  # (B, T, N + 2 * ours_num, D)
        h_f = rearrange(h_f, "b t n d -> b (t n) d")  # (B, T * (N + 2 * ours_num), D)
        h_b = rearrange(h_b, "b t n d -> b (t n) d")  # (B, T * (N + 2 * ours_num), D)
        h_f = torch.cat([cls_token, h_f], dim=1)  # (B, 1 + T * (N + 2 * ours_num), D)
        h_b = torch.cat([cls_token, h_b], dim=1)  # (B, 1 + T * (N + 2 * ours_num), D)

        seqlen = h_f.shape[1]  # (B, 1 + T * (N + ours_num), D)

        # We do matmul and transpose BLH -> HBL at the same time
        # NOTE: same as in_proj(hidden_states) but memory-efficient with the following operations
        xz_f = rearrange(
            self.in_proj.weight @ rearrange(h_f, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz_f = xz_f + rearrange(self.in_proj.bias.to(dtype=xz_f.dtype), "d -> d 1")

        xz_b = rearrange(
            self.in_proj.weight @ rearrange(h_b, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz_b = xz_b + rearrange(self.in_proj.bias.to(dtype=xz_b.dtype), "d -> d 1")

        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)
        # In the backward pass we write dx and dz next to each other to avoid torch.cat
        if self.use_fast_path and inference_params is None:  # Doesn't support outputting the states
            if self.bimamba:
                A_b = -torch.exp(self.A_b_log.float())
                out = mamba_inner_fn_no_out_proj(
                    xz_f,
                    self.conv1d.weight,
                    self.conv1d.bias,
                    self.x_proj.weight,
                    self.dt_proj.weight,
                    A,
                    None,  # input-dependent B
                    None,  # input-dependent C
                    self.D.float(),
                    delta_bias=self.dt_proj.bias.float(),
                    delta_softplus=True,
                )
                out_b = mamba_inner_fn_no_out_proj(
                    xz_b.flip([-1]),
                    self.conv1d_b.weight,
                    self.conv1d_b.bias,
                    self.x_proj_b.weight,
                    self.dt_proj_b.weight,
                    A_b,
                    None,
                    None,
                    self.D_b.float(),
                    delta_bias=self.dt_proj_b.bias.float(),
                    delta_softplus=True,
                )

                out_sampled = rearrange(out, "b d l -> b l d")
                out_sampled_b = rearrange(out_b, "b d l -> b l d")

                # remove the cls token and reshape to (B, T, L, D)

                forward_cls = out_sampled[:, 0 : 1, :]
                backward_cls = out_sampled_b[:, -1 : , :]

                out_sampled = rearrange(out_sampled[:, 1 : ], "b (t n) d -> b t n d", t=T)
                out_sampled_b = rearrange(out_sampled_b[:, : -1 ], "b (t n) d -> b t n d", t=T)

                out = out_sampled[:, :, : -ours_num, :]
                out_b = out_sampled_b[:, :, : -ours_num, :]
                out = rearrange(out, "b t n d -> b (t n) d")
                out_b = rearrange(out_b, "b t n d -> b (t n) d")
                out = torch.cat([forward_cls, out], dim=1)
                out_b = torch.cat([out_b, backward_cls], dim=1)

                # sample token
                out_sampled = F.linear(out_sampled[:, :, -ours_num - 1, :], self.out_proj.weight, self.out_proj.bias)
                out_sampled_b = F.linear(out_sampled_b[:, :, -ours_num - 1, :], self.out_proj.weight, self.out_proj.bias)
                out_sampled_b = torch.flip(out_sampled_b, dims=(1,))

                out = F.linear(out + out_b.flip([1]), self.out_proj.weight, self.out_proj.bias)
            else:
                raise NotImplementedError("Ours path is not implemented for non-bimamba")
        else:
            raise NotImplementedError("Ours path is not implemented for non-use_fast_path")
        return out, out_sampled, out_sampled_b


def insert_cls_token(x, cls_token, pos=None):
    B, L, D = x.shape
    if pos is None:
        pos = L // 2

    x_pre = x[:, : pos, :]
    x_post = x[:, pos : , :]
    return torch.cat([x_pre, cls_token, x_post], dim=1)


def remove_cls_token(x, pos=None):
    B, L, D = x.shape
    if pos is None:
        original_L = L - 1
        pos = original_L // 2

    if pos < 0 or pos >= L:
        raise ValueError(f"Position {pos} is invalid for length {L}")

    x_pre = x[:, :pos, :]
    x_post = x[:, pos+1:, :]
    cls = x[:, pos:pos+1, :]
    return cls, torch.cat([x_pre, x_post], dim=1)
