import torch

import torch.nn.functional as F

from einops import rearrange

from mamba_ssm.ops.selective_scan_interface import mamba_inner_fn_no_out_proj

def forward_mamba_peft(self, hidden_states, inference_params=None, T=1):
    """
    hidden_states: (B, L, D)
    Returns: same shape as hidden_states
    """

    batch, seqlen, dim = hidden_states.shape

    conv_state, ssm_state = None, None
    if inference_params is not None:
        raise NotImplementedError

    # We do matmul and transpose BLH -> HBL at the same time
    xz = rearrange(
        self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
        "d (b l) -> b d l",
        l=seqlen,
    )
    if self.in_proj.bias is not None:
        xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

    A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

    if self.scan_addition_num > 0:
        A_addi = -torch.exp(self.A_log_scan_addi.float())

        A = torch.cat([A_addi, A], dim=1)

    # In the backward pass we write dx and dz next to each other to avoid torch.cat
    if self.use_fast_path and inference_params is None:  # Doesn't support outputting the states
        if self.bimamba:
            A_b = -torch.exp(self.A_b_log.float())
            
            x_proj_weight = self.x_proj.weight
            x_proj_b_weight = self.x_proj_b.weight

            if self.scan_addition_num > 0:
                A_b_addi = -torch.exp(self.A_b_log_scan_addi.float())

                A_b = torch.cat([A_b_addi, A_b], dim=1)
                x_proj_weight = torch.cat([x_proj_weight[:self.dt_rank], self.x_proj_scan_addi.weight[:self.scan_addition_num], x_proj_weight[self.dt_rank: self.dt_rank + self.d_state], self.x_proj_scan_addi.weight[self.scan_addition_num:], x_proj_weight[-self.d_state:]], dim=0).contiguous()
                x_proj_b_weight = torch.cat([x_proj_b_weight[:self.dt_rank], self.x_proj_b_scan_addi.weight[:self.scan_addition_num], x_proj_b_weight[self.dt_rank: self.dt_rank + self.d_state], self.x_proj_b_scan_addi.weight[self.scan_addition_num:], x_proj_b_weight[-self.d_state:]], dim=0).contiguous()
            else:
                x_proj_weight = x_proj_weight
                x_proj_b_weight = x_proj_b_weight

            dt_proj_weight = self.dt_proj.weight
            dt_proj_b_weight = self.dt_proj_b.weight
            dt_proj_bias = self.dt_proj.bias.float()
            dt_proj_b_bias = self.dt_proj_b.bias.float()

            conv1d_weight = self.conv1d.weight
            
            conv1d_weight_b = self.conv1d_b.weight

            xz_f = xz
            xz_b = xz.flip([-1])

            out = mamba_inner_fn_no_out_proj(
                xz_f,
                conv1d_weight,
                self.conv1d.bias,
                x_proj_weight,
                dt_proj_weight,
                A,
                None,  # input-dependent B
                None,  # input-dependent C
                self.D.float(),
                delta_bias=dt_proj_bias,
                delta_softplus=True,
            )
            out_b = mamba_inner_fn_no_out_proj(
                xz_b,
                conv1d_weight_b,
                self.conv1d_b.bias,
                x_proj_b_weight,
                dt_proj_b_weight,
                A_b,
                None,
                None,
                self.D_b.float(),
                delta_bias=dt_proj_b_bias,
                delta_softplus=True,
            )

            # F.linear(rearrange(out_z, "b d l -> b l d"), out_proj_weight, out_proj_bias)
            out_ = rearrange(out + out_b.flip([-1]), "b d l -> b l d")

            out = F.linear(out_, self.out_proj.weight, self.out_proj.bias)

        else:
            raise NotImplementedError
    else:
        raise NotImplementedError
    return out
