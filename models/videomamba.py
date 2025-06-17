# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from torch import Tensor
from typing import Optional
import torch.utils.checkpoint as checkpoint

from einops import rearrange, repeat
from timm.models.vision_transformer import _cfg
from timm.models import register_model
from timm.layers import trunc_normal_

from timm.layers import DropPath, to_2tuple
from timm.models.vision_transformer import _load_weights

import math

from mamba_ssm.modules.mamba_simple import Mamba

from .adapter import Adapter
from .st_adapter import ST_Adapter

from .FNet import FNetBlock

from .STOP import TemporalPrompt_3

from .Ours import PromptAttention
from .Ours import Inner_Prompt
from .Ours import forward_ours_bi
from .Ours import insert_cls_token
from .Ours import remove_cls_token

from .mamba_peft import forward_mamba_peft

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


MODEL_PATH = 'your_model_path'
_MODELS = {
    "videomamba_t16_in1k": os.path.join(MODEL_PATH, "videomamba_t16_in1k_res224.pth"),
    "videomamba_s16_in1k": os.path.join(MODEL_PATH, "videomamba_s16_in1k_res224.pth"),
    "videomamba_m16_in1k": os.path.join(MODEL_PATH, "videomamba_m16_in1k_res224.pth"),
}


class Block(nn.Module):
    def __init__(
        self, dim, mixer_cls, norm_cls=nn.LayerNorm, fused_add_norm=False, 
        residual_in_fp32=False, drop_path=0., tuning_config=None, use_st_adapter=False
    ):
        """
        Simple block wrapping a mixer class with LayerNorm/RMSNorm and residual connection"

        This Block has a slightly different structure compared to a regular
        prenorm Transformer block.
        The standard block is: LN -> MHA/MLP -> Add.
        [Ref: https://arxiv.org/abs/2002.04745]
        Here we have: Add -> LN -> Mixer, returning both
        the hidden_states (output of the mixer) and the residual.
        This is purely for performance reasons, as we can fuse add and LayerNorm.
        The residual needs to be provided (except for the very first block).
        """
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.tuning_config = tuning_config
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"

        if self.tuning_config.ffn_adapt:
            self.adaptmlp = Adapter(d_model=dim,
                                    dropout=self.tuning_config.ffn_drop, bottleneck=self.tuning_config.ffn_num,
                                    init_option=self.tuning_config.ffn_adapter_init_option,
                                    adapter_scalar=self.tuning_config.ffn_adapter_scalar,
                                    adapter_layernorm_option=self.tuning_config.ffn_adapter_layernorm_option
                                    )
        elif self.tuning_config.joint_adapt:
            self.T_Adapter = Adapter(d_model=dim)
            self.S_Adapter = Adapter(d_model=dim)
            self.MLP_Adapter = Adapter(d_model=dim)
        elif self.tuning_config.st_adapter:
            self.st_adapter = ST_Adapter(in_channels=dim) if use_st_adapter else None

    def forward_features(
        self, hidden_states: Tensor, residual: Optional[Tensor] = None, inference_params=None,
        use_checkpoint=False
    ):
        r"""Pass the input through the encoder layer.

        Args:
            hidden_states: the sequence to the encoder layer (required).
            residual: hidden_states = Mixer(LN(residual))
        """
        if not self.fused_add_norm:
            residual = (residual + self.drop_path(hidden_states)) if residual is not None else hidden_states
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            hidden_states, residual = fused_add_norm_fn(
                hidden_states if residual is None else self.drop_path(hidden_states),
                self.norm.weight,
                self.norm.bias,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
                eps=self.norm.eps,
            )
        if use_checkpoint:
            hidden_states = checkpoint.checkpoint(self.mixer, hidden_states, inference_params)
        else:
            if self.tuning_config.ours and self.tuning_config.ours_bi:
                hidden_states, sample, sample_bi = self.mixer(hidden_states, inference_params=inference_params)
            else:
                hidden_states = self.mixer(hidden_states, inference_params=inference_params)

        if self.tuning_config.ours and self.tuning_config.ours_bi:
            return hidden_states, residual, sample, sample_bi
        else:
            return hidden_states, residual

    def forward(
        self, hidden_states: Tensor, residual: Optional[Tensor] = None, inference_params=None,
        use_checkpoint=False, t_dim=8, token_position=1
    ):
        if not self.tuning_config.joint_adapt:
            if self.tuning_config.ours and self.tuning_config.ours_bi:
                hidden_states, residual, sample, sample_bi = self.forward_features(
                    hidden_states, residual=residual, inference_params=inference_params, use_checkpoint=use_checkpoint
                )
            else:
                hidden_states, residual = self.forward_features(
                    hidden_states, residual=residual, inference_params=inference_params, use_checkpoint=use_checkpoint
                )
            if self.tuning_config.ffn_adapt:
                hidden_states = self.adaptmlp(hidden_states, add_residual=True)
            elif self.tuning_config.st_adapter and self.st_adapter is not None:
                hidden_states = self.st_adapter(hidden_states, T=t_dim)
        else:
            B = hidden_states.shape[0]
            # T-Adapter
            hidden_states = torch.cat((hidden_states[:, :token_position, :], 
                                       rearrange(hidden_states[:, token_position:, :], 'b (t n) d -> b (n t) d', b=B, t=t_dim)), 
                                       dim=1)
            if residual is not None:
                residual = torch.cat((residual[:, :token_position, :],
                                        rearrange(residual[:, token_position:, :], 'b (t n) d -> b (n t) d', b=B, t=t_dim)),
                                        dim=1)
            hidden_states, residual = self.forward_features(
                hidden_states, residual=residual, inference_params=inference_params, use_checkpoint=use_checkpoint
            )
            hidden_states = self.T_Adapter(hidden_states, add_residual=False)
            # S-Adapter
            hidden_states = torch.cat((hidden_states[:, :token_position, :],
                                        rearrange(hidden_states[:, token_position:, :], 'b (n t) d -> b (t n) d', b=B, t=t_dim)),
                                        dim=1)
            if residual is not None:
                residual = torch.cat((residual[:, :token_position, :],
                                        rearrange(residual[:, token_position:, :], 'b (n t) d -> b (t n) d', b=B, t=t_dim)),
                                        dim=1)
            hidden_states, residual = self.forward_features(
                hidden_states, residual=residual, inference_params=inference_params, use_checkpoint=use_checkpoint
            )
            hidden_states = self.S_Adapter(hidden_states, add_residual=False)
            # MLP-Adapter
            hidden_states = self.MLP_Adapter(hidden_states, add_residual=True)

        if self.tuning_config.ours and self.tuning_config.ours_bi:
            return hidden_states, residual, sample, sample_bi
        else:
            return hidden_states, residual

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)


def create_block(
    d_model,
    ssm_cfg=None,
    norm_epsilon=1e-5,
    drop_path=0.,
    rms_norm=True,
    residual_in_fp32=True,
    fused_add_norm=True,
    layer_idx=None,
    bimamba=True,
    device=None,
    dtype=None,
    tuning_config=None,
    use_st_adapter=False,
):
    factory_kwargs = {"device": device, "dtype": dtype}
    if ssm_cfg is None:
        ssm_cfg = {}
    mixer_cls = partial(Mamba, layer_idx=layer_idx, bimamba=bimamba, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon)
    block = Block(
        dim=d_model,
        mixer_cls=mixer_cls,
        norm_cls=norm_cls,
        drop_path=drop_path,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
        tuning_config=tuning_config,
        use_st_adapter=use_st_adapter,
    )
    block.layer_idx = layer_idx
    return block


# https://github.com/huggingface/transformers/blob/c28d04e9e252a1a099944e325685f14d242ecdcd/src/transformers/models/gpt2/modeling_gpt2.py#L454
def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,  # Now only used for embedding layer.
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


def segm_init_weights(m):
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, kernel_size=1, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.tubelet_size = kernel_size

        self.proj = nn.Conv3d(
            in_chans, embed_dim, 
            kernel_size=(kernel_size, patch_size[0], patch_size[1]),
            stride=(kernel_size, patch_size[0], patch_size[1])
        )

    def forward(self, x):
        x = self.proj(x)
        return x


class VisionMamba(nn.Module):
    def __init__(
            self, 
            img_size=224, 
            patch_size=16, 
            depth=24, 
            embed_dim=192, 
            channels=3, 
            num_classes=1000,
            drop_rate=0.,
            drop_path_rate=0.1,
            ssm_cfg=None, 
            norm_epsilon=1e-5, 
            initializer_cfg=None,
            fused_add_norm=True,
            rms_norm=True, 
            residual_in_fp32=True,
            bimamba=True,
            # video
            kernel_size=1, 
            num_frames=8, 
            fc_drop_rate=0., 
            device=None,
            dtype=None,
            # checkpoint
            use_checkpoint=False,
            checkpoint_num=0,
            # tuning
            tuning_config=None,
            # for timm compatibility
            pretrained_cfg=None,
            pretrained_cfg_overlay=None,
            cache_dir='',
        ):
        factory_kwargs = {"device": device, "dtype": dtype} # follow MambaLMHeadModel
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.use_checkpoint = use_checkpoint
        self.checkpoint_num = checkpoint_num
        self.tuning_config = tuning_config
        self.depth = depth

        if self.tuning_config.joint_adapt:
            self.depth = depth // 2
        print(f'Use checkpoint: {use_checkpoint}')
        print(f'Checkpoint number: {checkpoint_num}')

        # pretrain parameters
        self.num_classes = num_classes
        self.d_model = self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size,
            kernel_size=kernel_size,
            in_chans=channels, embed_dim=embed_dim
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, self.embed_dim))
        self.temporal_pos_embedding = nn.Parameter(torch.zeros(1, num_frames // kernel_size, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.head_drop = nn.Dropout(fc_drop_rate) if fc_drop_rate > 0 else nn.Identity()
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, self.depth)]  # stochastic depth decay rule
        inter_dpr = [0.0] + dpr
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
        # mamba blocks
        if not self.tuning_config.st_adapter:
            self.layers = nn.ModuleList(
                [
                    create_block(
                        embed_dim,
                        ssm_cfg=ssm_cfg,
                        norm_epsilon=norm_epsilon,
                        rms_norm=rms_norm,
                        residual_in_fp32=residual_in_fp32,
                        fused_add_norm=fused_add_norm,
                        layer_idx=i,
                        bimamba=bimamba,
                        drop_path=inter_dpr[i],
                        tuning_config=self.tuning_config,
                        **factory_kwargs,
                    )
                    for i in range(self.depth)
                ]
            )
        else:
            self.layers = nn.ModuleList(
                [
                    create_block(
                        embed_dim,
                        ssm_cfg=ssm_cfg,
                        norm_epsilon=norm_epsilon,
                        rms_norm=rms_norm,
                        residual_in_fp32=residual_in_fp32,
                        fused_add_norm=fused_add_norm,
                        layer_idx=i,
                        bimamba=bimamba,
                        drop_path=inter_dpr[i],
                        tuning_config=self.tuning_config,
                        use_st_adapter=i >= self.depth - 6,
                        **factory_kwargs,
                    )
                    for i in range(self.depth)
                ]
            )
        
        # output head
        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(embed_dim, eps=norm_epsilon, **factory_kwargs)

        # original init
        self.apply(segm_init_weights)
        self.head.apply(segm_init_weights)
        trunc_normal_(self.pos_embed, std=.02)

        # mamba init
        self.apply(
            partial(
                _init_weights,
                n_layer=self.depth,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )

        if self.tuning_config.svp_on:
            self.init_svp(self.depth)
        elif self.tuning_config.vpt_on:
            self.init_vpt(self.depth)
        elif self.tuning_config.dgl:
            self.init_dgl(self.depth, num_frames=num_frames)
        elif self.tuning_config.vfpt_on:
            self.init_vfpt(self.depth)
        elif self.tuning_config.stop_on:
            self.stop = TemporalPrompt_3(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)

            self.stop_inter_params = nn.ParameterList(
                [
                    nn.Parameter(torch.empty(1, 1, 8, self.embed_dim)) for _ in range(num_frames)
                ]
            )

            for param in self.stop_inter_params:
                torch.nn.init.xavier_uniform_(param.data)
        elif self.tuning_config.ours:
            spatial_size = img_size // patch_size
            self.inner_prompt = Inner_Prompt(in_channels=self.embed_dim, hidden_channels=self.tuning_config.ours_inner_dim, spatial_size=spatial_size)


            self.dynamic_scales = nn.ParameterList(
                [
                    nn.Parameter(torch.zeros(1)) for _ in range(self.depth - 1)
                ]
            )

            self.prompt_attentions = nn.ModuleList(
                [
                    PromptAttention(dim=embed_dim, hidden_dim=self.tuning_config.ours_attn_dim) for _ in range(self.tuning_config.ours_num)
                ]
            )

            if self.tuning_config.ours_bi:
                for layer in self.layers:
                    raw_bound_method = forward_ours_bi.__get__(layer.mixer, type(layer.mixer))
                    bound_forward = partial(
                        raw_bound_method,
                        T=num_frames,
                        ours_num=self.tuning_config.ours_num
                    )
                    layer.mixer.forward = bound_forward

            '''self.prompt_attentions_bi = nn.ModuleList(
                [
                    PromptAttention(dim=embed_dim, hidden_dim=self.tuning_config.ours_attn_dim) for _ in range(self.tuning_config.ours_num)
                ]
            )'''
        elif self.tuning_config.addi_scan:
            self.init_addi_scan()

    def init_vpt(self, depth):
        assert self.tuning_config.vpt_num > 0, self.tuning_config.vpt_num
        # properly registered
        self.vpt_embeddings = nn.ParameterList(  # batch, num_prompt, embed_dim
            [nn.Parameter(torch.empty(1, self.tuning_config.vpt_num, self.embed_dim)) for _ in
                range(depth)])
        for eee in self.vpt_embeddings:
            torch.nn.init.xavier_uniform_(eee.data)

    def init_dgl(self, depth, num_frames=8):
        # properly registered
        self.dgl_embeddings = nn.ParameterList(  # batch, num_prompt, embed_dim
            [nn.Parameter(torch.empty(1, 80, self.embed_dim)) for _ in
                range(depth)])
        for eee in self.dgl_embeddings:
            torch.nn.init.xavier_uniform_(eee.data)

        self.dgl_inter_params = nn.Parameter(torch.empty(1, num_frames, 8, self.embed_dim))
        torch.nn.init.xavier_uniform_(self.dgl_inter_params.data)


    def init_vfpt(self, depth):
        assert self.tuning_config.vfpt_p_num > 0 and self.tuning_config.vfpt_p_num >= self.tuning_config.vfpt_f_num
        # properly registered
        self.vfpt_embeddings = nn.ParameterList(  # batch, num_prompt, embed_dim
            [nn.Parameter(torch.empty(1, self.tuning_config.vfpt_p_num, self.embed_dim)) for _ in
                range(depth)])
        self.FT = FNetBlock()
        for eee in self.vfpt_embeddings:
            torch.nn.init.xavier_uniform_(eee.data)

    def init_svp(self, depth):
        self.prompt_dropout = nn.Dropout(self.tuning_config.svp_drop)

        svp_shared_layers = self.tuning_config.svp_shared_layers if self.tuning_config.svp_shared_layers <= depth else depth
        shared_cnt = depth // svp_shared_layers
        self.prompt_scale = nn.Parameter(torch.zeros([depth, self.embed_dim]))
        self.prompt_shared_scale = nn.Parameter(torch.zeros([shared_cnt, self.embed_dim]))
        self.prompt_generator_shared = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.SiLU(),
            )
            for _ in range(shared_cnt)
        )
        self.prompt_generator = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.embed_dim, 64),
                nn.Linear(64, self.embed_dim),
                nn.SiLU(),
            )
            for _ in range(depth)
        )

    def incorporate_svp_prompt(self, hidden_states, token_position, current_depth):

        result = hidden_states.clone()

        svp_shared_layers = self.tuning_config.svp_shared_layers if self.tuning_config.svp_shared_layers <= self.depth else self.depth
        shared_idx = current_depth // svp_shared_layers
        shared_prompt = self.prompt_dropout(
            self.prompt_generator_shared[shared_idx](hidden_states[:, :token_position, :])) * self.prompt_shared_scale[shared_idx]

        head_prompt = self.prompt_dropout(
            self.prompt_generator[current_depth](hidden_states[:, :token_position, :])) * self.prompt_scale[current_depth]
        result[:, :token_position, :] = hidden_states[:, :token_position, :] + head_prompt + shared_prompt

        tail_prompt = self.prompt_dropout(
            self.prompt_generator[current_depth](hidden_states[:, token_position:, :])) * self.prompt_scale[current_depth]
        result[:, token_position:, :] = hidden_states[:, token_position:, :] + tail_prompt + shared_prompt

        return result

    def init_addi_scan(self):
        for layer in self.layers:
            d_state = layer.mixer.d_state
            d_inner = layer.mixer.d_inner
            device = layer.mixer.A_log.device
            dtype= layer.mixer.A_log.dtype
            
            A_scan_addi_log= repeat(layer.mixer.A_log.data[:, 0], "d -> d n",
                n=self.tuning_config.addi_scan_num,
            ).contiguous()
   
            layer.mixer.A_log_scan_addi = nn.Parameter(A_scan_addi_log)
            layer.mixer.A_log_scan_addi._no_weight_decay = True
            layer.mixer.x_proj_scan_addi = nn.Linear(
                d_inner, self.tuning_config.addi_scan_num * 2, bias=False, dtype=dtype, device=device
            )

            A_b_scan_addi_log= repeat(layer.mixer.A_b_log.data[:, 0], "d -> d n",
                n=self.tuning_config.addi_scan_num,
            ).contiguous()

            layer.mixer.A_b_log_scan_addi = nn.Parameter(A_b_scan_addi_log)
            layer.mixer.A_b_log_scan_addi._no_weight_decay = True,
            layer.mixer.x_proj_b_scan_addi = nn.Linear(
                d_inner, self.tuning_config.addi_scan_num * 2, bias=False, dtype=dtype, device=device
            )

            layer.mixer.scan_addition_num=self.tuning_config.addi_scan_num

            bound_method = forward_mamba_peft.__get__(layer.mixer, type(layer.mixer))
            layer.mixer.forward = bound_method


    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "temporal_pos_embedding"}

    def get_num_layers(self):
        return len(self.layers)

    @torch.jit.ignore()
    def load_pretrained(self, checkpoint_path, prefix=""):
        _load_weights(self, checkpoint_path, prefix)

    def forward_features(self, x, inference_params=None):
        if self.tuning_config.stop_on:
            x = rearrange(x, 'b c t h w -> b t c h w')
            x = self.stop(x)
            x = rearrange(x, 'b t c h w -> b c t h w')

        x = self.patch_embed(x)

        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(B * T, H * W, C)

        cls_token = self.cls_token.expand(x.shape[0], -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_token, x), dim=1) # (B * T, N + 1, C)
        x = x + self.pos_embed

        N = H * W

        if self.tuning_config.stop_on:
            x = rearrange(x, '(b t) n m -> b t n m', b=B, t=T)

            temporal_prompts = []

            for frame_idx in range(T - 1):
                temporal_prompt = self.stop.get_inter_frame_prompt(x[:, frame_idx : frame_idx + 2, :, :], frame_idx)
                temporal_prompt = rearrange(temporal_prompt, 't b m d -> b t m d')
                temporal_prompt = temporal_prompt + self.stop_inter_params[frame_idx].expand(B, -1, -1, -1)
                temporal_prompts.append(temporal_prompt)

            temporal_prompts.append(temporal_prompts[-1])

            temporal_prompts_tensor = torch.stack(temporal_prompts, dim=1) # B T p n m
            temporal_prompts_tensor = temporal_prompts_tensor.squeeze(2)
            temporal_prompts_tensor = rearrange(temporal_prompts_tensor, 'b t n m -> (b t) n m', b=B, t=T)
            x = rearrange(x, 'b t n m -> (b t) n m', b=B, t=T)
            x = torch.cat([x, temporal_prompts_tensor], dim=1)

        # temporal pos
        cls_tokens = x[:B, :1, :]
        x = x[:, 1:] # remove cls token, (B * T, N, C)
        x = rearrange(x, '(b t) n m -> (b n) t m', b=B, t=T)
        x = x + self.temporal_pos_embedding
        x = rearrange(x, '(b n) t m -> b (t n) m', b=B, t=T)

        if self.tuning_config.ours:
            if self.tuning_config.ours_bi:
                #x_expanded = torch.cat((zeros, x_reshaped, zeros), dim=2) # B T (N + ours_num * 2) D
                sample = None
                sample_bi = None
                x_reshaped = rearrange(x, 'b (t n) d -> b t n d', t=T, n=N)
                forward_ones = torch.ones((1, x_reshaped.shape[1], self.tuning_config.ours_num, x_reshaped.shape[3]), dtype=x_reshaped.dtype, device=x_reshaped.device).expand(B, -1, -1, -1)
                backward_ones = torch.ones((1, x_reshaped.shape[1], self.tuning_config.ours_num, x_reshaped.shape[3]), dtype=x_reshaped.dtype, device=x_reshaped.device).expand(B, -1, -1, -1)
                x_expanded = torch.cat((backward_ones, x_reshaped, forward_ones), dim=2) # B T (N + ours_num * 2) D
                x = rearrange(x_expanded, 'b t n d -> b (t n) d')
            else:
                x_reshaped = rearrange(x, 'b (t n) d -> b t n d', t=T, n=N)
                zeros = torch.zeros((1, x_reshaped.shape[1], self.tuning_config.ours_num, x_reshaped.shape[3]), dtype=x_reshaped.dtype, device=x_reshaped.device).expand(B, -1, -1, -1)
                x_expanded = torch.cat((x_reshaped, zeros), dim=2) # B T (N + ours_num) D
                x = rearrange(x_expanded, 'b t n d -> b (t n) d')
                '''split_idx = N // 2
                part1 = x_reshaped[:, :, : split_idx, :]
                part2 = x_reshaped[:, :, split_idx :, :]
                x_expanded = torch.cat([part1, zeros, part2], dim=2)'''

        elif self.tuning_config.dgl:
            dgl_inters = self.dgl_inter_params.expand(B, -1, -1, -1)
            x_reshaped = rearrange(x, 'b (t n) d -> b t n d', t=T, n=N)
            x_expanded = torch.cat((x_reshaped, dgl_inters), dim=2) # B T (N + 8) D
            x = rearrange(x_expanded, 'b t n d -> b (t n) d')

        token_position = 1
        #x = insert_cls_token(x, cls_tokens, token_position)
        x = torch.cat((cls_tokens, x), dim=1)
        #x = torch.cat((x, cls_tokens), dim=1)

        x = self.pos_drop(x)

        # mamba impl
        residual = None
        hidden_states = x
        for idx, layer in enumerate(self.layers):

            if self.tuning_config.svp_on:
                hidden_states = self.incorporate_svp_prompt(hidden_states, token_position, idx)
            elif self.tuning_config.vpt_on:
                vpt_eee = self.vpt_embeddings[idx].expand(B, -1, -1)
                hidden_states = torch.cat([vpt_eee, hidden_states], dim=1)
                if residual is not None:
                    residual = torch.cat([vpt_eee, residual], dim=1)
            elif self.tuning_config.dgl:
                dgl_eee = self.dgl_embeddings[idx].expand(B, -1, -1)
                hidden_states = torch.cat([dgl_eee, hidden_states], dim=1)
                if residual is not None:
                    residual = torch.cat([dgl_eee, residual], dim=1)
            elif self.tuning_config.vfpt_on:
                if self.tuning_config.vfpt_f_num !=  self.tuning_config.vfpt_p_num:
                    deep_prompt_emb = (self.vfpt_embeddings[idx].expand(B, -1, -1))[:, self.tuning_config.vfpt_f_num:, :]
                deep_prompt_fourier_emb = (self.vfpt_embeddings[idx].expand(B, -1, -1))[:, :self.tuning_config.vfpt_f_num, :]
                hidden_states = torch.cat([self.FT(deep_prompt_fourier_emb), deep_prompt_emb, hidden_states], dim=1)
                if residual is not None:
                    residual = torch.cat([self.FT(deep_prompt_fourier_emb), deep_prompt_emb, residual], dim=1)
            elif self.tuning_config.ours:
                last_tokens = hidden_states[:, 1:, :]
                #cls, last_tokens = remove_cls_token(hidden_states, token_position)
                #last_tokens = hidden_states[:, :-1, :]
                last_tokens = rearrange(last_tokens, 'b (t n) d -> b t n d', t=T)

                #_, hidden_reshaped = remove_cls_token(hidden_states, token_position)
                #hidden_reshaped = hidden_states[:, :-1, :]
                #hidden_reshaped = rearrange(hidden_reshaped, 'b (t n) d -> b t n d', t=T)
                hidden_reshaped = rearrange(hidden_states[:, 1:, :], 'b (t n) d -> b t n d', t=T)

                '''hidden_part1 = hidden_reshaped[:, :, : split_idx, :]
                hidden_part2 = hidden_reshaped[:, :, split_idx + self.tuning_config.ours_num :, :]
                feature_maps, inters = self.inner_prompt(torch.cat((hidden_part1, hidden_part2), dim=2)) # B T N D
                '''

                if self.tuning_config.ours_bi:
                    feature_maps, inters = self.inner_prompt(hidden_reshaped[:, :, self.tuning_config.ours_num : self.tuning_config.ours_num + N, :])
                else:
                    feature_maps, inters = self.inner_prompt(hidden_reshaped[:, :, 0 : N, :])
                #hidden_reshaped[:, :, 0 : N, :] = hidden_reshaped[:, :, 0 : N, :] + self.inner_prompts[idx // 16](hidden_reshaped[:, :, 0 : N, :])

                if idx > 0:
                    if not self.tuning_config.ours_bi:
                        sampled_tokens = last_tokens[:, :, N - 1, :].clone() # B T D
                    else:
                        sampled_tokens = sample
                    #sampled_tokens = last_tokens[:, :, split_idx - 1, :].clone() # B T D

                    with torch.no_grad():
                        distributions = F.softmax(feature_maps.detach(), dim=-1) # [B, T, N, D]
                        entropy = -torch.sum(distributions * torch.log(distributions + 1e-10), dim=-1) # [B, T, N]
                        importance = 1.0 - entropy/entropy.max() # [B, T, N]
                        importance_mean = importance.mean(dim=-1) # [B, T]
                        importance_weights = F.softmax(importance_mean, dim=1) # [B, T]
                    importance_weights = importance_weights.detach()

                    scaling_factor = self.dynamic_scales[idx - 1] * importance_weights.unsqueeze(-1)
                    weighted_tokens = sampled_tokens * (1 + scaling_factor)
                    if self.tuning_config.no_es:
                        weighted_tokens = sampled_tokens
                    if self.tuning_config.no_sv:
                        inters = 1
                    if self.tuning_config.ours_bi:
                        weighted_tokens_bi = sample_bi * (1 + scaling_factor)

                    for i in range(self.tuning_config.ours_num):
                        #hidden_reshaped[:, :, split_idx + i, :] = self.prompt_attentions[i](weighted_tokens) * inters
                            #hidden_reshaped[:, :, -(self.tuning_config.ours_num-i), :] = weighted_tokens + self.prompt_attentions[i](weighted_tokens) * inters
                        hidden_reshaped[:, :, -(self.tuning_config.ours_num-i), :] = self.prompt_attentions[i](weighted_tokens) * inters
                        if self.tuning_config.ours_bi:
                            hidden_reshaped[:, :, i, :] = self.prompt_attentions[i](weighted_tokens_bi) * inters

                if not self.tuning_config.ours_bi:
                    hidden_reshaped[:, :, 0 : N, :] = hidden_reshaped[:, :, 0 : N, :] + feature_maps
                else:
                    hidden_reshaped[:, :, self.tuning_config.ours_num : self.tuning_config.ours_num + N, :] = hidden_reshaped[:, :, self.tuning_config.ours_num : self.tuning_config.ours_num + N, :] + feature_maps


                '''hidden_part1 = hidden_reshaped[:, :, : split_idx, :]
                hidden_part2 = hidden_reshaped[:, :, split_idx + self.tuning_config.ours_num :, :]
                hidden_prompted = torch.cat((hidden_part1, hidden_part2), dim=2) + feature_maps
                hidden_reshaped[:, :, : split_idx, :] = hidden_prompted[:, :, : split_idx, :]
                hidden_reshaped[:, :, split_idx + self.tuning_config.ours_num :, :] = hidden_prompted[:, :, split_idx :, :]'''

                hidden_flat = rearrange(hidden_reshaped, 'b t n d -> b (t n) d')
                hidden_states = torch.cat([hidden_states[:, :1, :], hidden_flat], dim=1)
                #hidden_states = insert_cls_token(hidden_flat, cls, token_position)
                #hidden_states = torch.cat([hidden_flat, hidden_states[:, -1:, :]], dim=1)


            if self.use_checkpoint and idx < self.checkpoint_num:
                if self.tuning_config.ours and self.tuning_config.ours_bi:
                    hidden_states, residual, sample, sample_bi = layer(
                        hidden_states, residual, inference_params=inference_params,
                        use_checkpoint=True, t_dim=T
                    )
                else:
                    hidden_states, residual = layer(
                        hidden_states, residual, inference_params=inference_params,
                        use_checkpoint=True, t_dim=T
                    )
            else:
                if self.tuning_config.ours and self.tuning_config.ours_bi:
                    hidden_states, residual, sample, sample_bi = layer(
                        hidden_states, residual, inference_params=inference_params, t_dim=T
                    )
                else:
                    hidden_states, residual = layer(
                        hidden_states, residual, inference_params=inference_params, t_dim=T
                    )

            if self.tuning_config.vpt_on:
                hidden_states = hidden_states[:, self.tuning_config.vpt_num:, :]
                if residual is not None:
                    residual = residual[:, self.tuning_config.vpt_num:, :]
            elif self.tuning_config.dgl:
                hidden_states = hidden_states[:, 80:, :]
                if residual is not None:
                    residual = residual[:, 80:, :]
            elif self.tuning_config.vfpt_on:
                hidden_states = hidden_states[:, self.tuning_config.vfpt_p_num:, :]
                if residual is not None:
                    residual = residual[:, self.tuning_config.vfpt_p_num:, :]


        if not self.fused_add_norm:
            if residual is None:
                residual = hidden_states
            else:
                residual = residual + self.drop_path(hidden_states)
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            # Set prenorm=False here since we don't need the residual
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            hidden_states = fused_add_norm_fn(
                self.drop_path(hidden_states),
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        # return only cls token
        return hidden_states[:, 0, :]
        #return hidden_states[:, token_position, :]
        #return hidden_states[:, -1, :]

    def forward(self, x, inference_params=None):
        x = self.forward_features(x, inference_params)
        x = self.head(self.head_drop(x))
        return x


def inflate_weight(weight_2d, time_dim, center=True):
    print(f'Init center: {center}')
    if center:
        weight_3d = torch.zeros(*weight_2d.shape)
        weight_3d = weight_3d.unsqueeze(2).repeat(1, 1, time_dim, 1, 1)
        middle_idx = time_dim // 2
        weight_3d[:, :, middle_idx, :, :] = weight_2d
    else:
        weight_3d = weight_2d.unsqueeze(2).repeat(1, 1, time_dim, 1, 1)
        weight_3d = weight_3d / time_dim
    return weight_3d


def load_state_dict(model, state_dict, center=True):
    state_dict_3d = model.state_dict()
    for k in state_dict.keys():
        if k in state_dict_3d.keys() and state_dict[k].shape != state_dict_3d[k].shape:
            if len(state_dict_3d[k].shape) <= 3:
                print(f'Ignore: {k}')
                continue
            print(f'Inflate: {k}, {state_dict[k].shape} => {state_dict_3d[k].shape}')
            time_dim = state_dict_3d[k].shape[2]
            state_dict[k] = inflate_weight(state_dict[k], time_dim, center=center)
    
    del state_dict['head.weight']
    del state_dict['head.bias']
    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)


@register_model
def videomamba_tiny(pretrained=False, **kwargs):
    model = VisionMamba(
        patch_size=16, 
        embed_dim=192, 
        depth=24, 
        rms_norm=True, 
        residual_in_fp32=True, 
        fused_add_norm=True, 
        **kwargs
    )
    model.default_cfg = _cfg()
    if pretrained:
        print('load pretrained weights')
        state_dict = torch.load(_MODELS["videomamba_t16_in1k"], map_location='cpu')
        load_state_dict(model, state_dict, center=True)
    return model


@register_model
def videomamba_small(pretrained=False, **kwargs):
    model = VisionMamba(
        patch_size=16, 
        embed_dim=384, 
        depth=24, 
        rms_norm=True, 
        residual_in_fp32=True, 
        fused_add_norm=True, 
        **kwargs
    )
    model.default_cfg = _cfg()
    if pretrained:
        print('load pretrained weights')
        state_dict = torch.load(_MODELS["videomamba_s16_in1k"], map_location='cpu')
        load_state_dict(model, state_dict, center=True)
    return model


@register_model
def videomamba_middle(pretrained=False, **kwargs):
    model = VisionMamba(
        patch_size=16, 
        embed_dim=576, 
        depth=32, 
        rms_norm=True, 
        residual_in_fp32=True, 
        fused_add_norm=True, 
        **kwargs
    )
    model.default_cfg = _cfg()
    if pretrained:
        print('load pretrained weights')
        state_dict = torch.load(_MODELS["videomamba_m16_in1k"], map_location='cpu')
        load_state_dict(model, state_dict, center=True)
    return model


if __name__ == '__main__':
    import time
    from fvcore.nn import FlopCountAnalysis
    from fvcore.nn import flop_count_table
    import numpy as np

    seed = 4217
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    num_frames = 8
    img_size = 224

    # To evaluate GFLOPs, pleaset set `rms_norm=False` and `fused_add_norm=False`
    model = videomamba_middle(num_frames=num_frames).cuda()
    flops = FlopCountAnalysis(model, torch.rand(1, 3, num_frames, img_size, img_size).cuda())
    s = time.time()
    print(flop_count_table(flops, max_depth=1))
    print(time.time()-s)
