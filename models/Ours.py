import torch
import torch.nn as nn

import torch.nn.functional as F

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
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=8)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        x = x.permute(1, 0, 2) # [T, B, D]

        attn_output, _ = self.attention(x, x, x)

        attn_output = attn_output.permute(1, 0, 2)

        scaled_output = attn_output * self.scale
        return scaled_output


class DynamicPromptAllocator:

    def __init__(self, total_prompts):
        self.total_prompts = total_prompts
    
    def compute_frame_differences(self, feature_maps):
        """
        Args:
            feature_maps: [B, T, N, D]
        
        Returns:
            diffs_tensor: [B, T]
            or None: when T <= 1
        """
        feature_maps_detached = feature_maps.detach()
        _, T, _, _ = feature_maps_detached.shape

        frame_features = torch.mean(feature_maps_detached, dim=2)  # B T D

        frame_diffs = []
        for t in range(1, T):
            sim = F.cosine_similarity(frame_features[:, t - 1], frame_features[:, t], dim=-1)  
            diff = 1.0 - sim
            if t == 1:
                frame_diffs.append(diff)
            frame_diffs.append(diff)

        if T <= 1 or len(frame_diffs) == 0:
            return None

        diffs_tensor = torch.stack(frame_diffs, dim=1)  # B T

        min_diffs, _ = torch.min(diffs_tensor, dim=1, keepdim=True)
        max_diffs, _ = torch.max(diffs_tensor, dim=1, keepdim=True)

        diff_range = torch.clamp(max_diffs - min_diffs, min=1e-5)
        norm_diffs = (diffs_tensor - min_diffs) / diff_range

        return norm_diffs

    def allocate_prompt_tokens(self, norm_diffs):
        """  
        Args:
            norm_diffs: [B, T] or None
        
        Returns:
            prompt_counts: [B, T]
            or [] when norm_diffs is None
        """
        if norm_diffs is None:
            return []
    
        B, T = norm_diffs.shape

        if (norm_diffs.abs() < 1e-6).all():
            base_count = torch.ones(B, T, dtype=torch.int, device=norm_diffs.device) * (self.total_prompts // T)
            remainder = self.total_prompts % T
            assert remainder == 0
            return base_count

        normalized_diffs = norm_diffs / (norm_diffs.sum(dim=1, keepdim=True) + 1e-8)
        prompt_counts = (normalized_diffs * self.total_prompts).floor().int()

        remaining = self.total_prompts - prompt_counts.sum(dim=1, keepdim=True)
        prompt_counts[:, -1] += remaining.squeeze(1)

        return prompt_counts

    def construct_sequence_with_prompts(self, hidden_states, prompts, 
                                  prompt_counts, T, N, residual=None):
        """
        Args:
            hidden_states: [B, L, D], with CLS token
            prompts: [B, T, D]
            prompt_counts: [B, T], number of prompts to insert after frames or [], note that the sum of dim 2 is P = total_prompts
            T: number of frames
            N: number of tokens per frame
            residual: Optional[Tensor]
        
        Returns:
            hidden_states_with_prompt: [B, L', D], L' = L + P'
            prompt_positions: list of B lists, each containing indices where prompts are inserted for that batch
            adjusted_residual: Optional[Tensor]
        """
        B, _, D = hidden_states.shape

        prompt_positions = [[] for _ in range(B)]

        final_sequences = []
        final_residuals = [] if residual is not None else None

        for b in range(B):
            current_hidden = hidden_states[b]  # [L, D]
            current_prompt_counts = prompt_counts[b]  # [T]

            sequence_parts = []
            residual_parts = [] if residual is not None else None
            current_pos = 0
            prompt_index = 0

            sequence_parts.append(current_hidden[0 : 1])  # [1, D]
            if residual is not None:
                residual_parts.append(residual[b, 0 : 1])  # [1, D]
            current_pos += 1

            for t in range(T):
                frame_start = 1 + t * N

                frame_tokens = current_hidden[frame_start : frame_start + N]  # [N, D]
                sequence_parts.append(frame_tokens)
                if residual is not None:
                    residual_parts.append(residual[b, frame_start : frame_start + N])
                current_pos += N

                num_prompts_after_frame = current_prompt_counts[t].item()
                if num_prompts_after_frame > 0:
                    frame_prompts = prompts[b, prompt_index : prompt_index + num_prompts_after_frame]
                    #frame_prompts = prompts[b, t, : num_prompts_after_frame]  # [P, D]
                    prompt_index += num_prompts_after_frame
                    sequence_parts.append(frame_prompts)

                    if residual is not None:
                        residual_parts.append(frame_prompts)

                    for p in range(num_prompts_after_frame):
                        prompt_positions[b].append(current_pos + p)
                    current_pos += num_prompts_after_frame

            current_sequence = torch.cat(sequence_parts, dim=0)  # [L', D]
            final_sequences.append(current_sequence)

            if residual is not None:
                current_residual = torch.cat(residual_parts, dim=0)  # [L', D]
                final_residuals.append(current_residual)

        hidden_states_with_prompt = torch.stack(final_sequences, dim=0)  # [B, L', D]

        adjusted_residual = None
        if residual is not None:
            adjusted_residual = torch.stack(final_residuals, dim=0)  # [B, L', D]

        return hidden_states_with_prompt, prompt_positions, adjusted_residual


    def remove_prompts(self, hidden_states_processed, residual_processed, prompt_positions):
        """
        Args:
            hidden_states_processed: [B, L', D]
            residual_processed: [B, L', D]
            prompt_positions: list of B lists, each containing indices where prompts are inserted for that batch
        
        Returns:
            hidden_states: [B, L, D]
            residual: [B, L, D]
        """

        B, L_prime, _ = hidden_states_processed.shape
        result_hidden_states = []
        result_residuals = [] if residual_processed is not None else None

        for b in range(B):
            positions_to_remove = set(prompt_positions[b])
            keep_indices = [i for i in range(L_prime) if i not in positions_to_remove]
            keep_indices_tensor = torch.tensor(keep_indices, device=hidden_states_processed.device, dtype=torch.long)

            current_hidden = hidden_states_processed[b].index_select(0, keep_indices_tensor)
            result_hidden_states.append(current_hidden)

            if residual_processed is not None:
                current_residual = residual_processed[b].index_select(0, keep_indices_tensor)
                result_residuals.append(current_residual)

        hidden_states = torch.stack(result_hidden_states, dim=0)
        
        residual = None
        if residual_processed is not None:
            residual = torch.stack(result_residuals, dim=0)

        return hidden_states, residual
    
