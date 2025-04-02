import torch
import torch.nn as nn

import math

from skimage.metrics import structural_similarity as ssim

class PromptAttention_pos_embed(nn.Module):
    def __init__(self, dim, num_frames = 8):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=8)
        self.scale = nn.Parameter(torch.ones(1))

        position_encoding = torch.zeros(1, num_frames, dim)
        position = torch.arange(0, num_frames).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))
        position_encoding[0, :, 0::2] = torch.sin(position * div_term)
        position_encoding[0, :, 1::2] = torch.cos(position * div_term)

        self.register_buffer('fixed_pos_encoding', position_encoding)
        self.pos_embedding = nn.Parameter(torch.empty(1, num_frames, dim))
        nn.init.xavier_normal_(self.pos_embedding.data)
        self.pos_ratio = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, x):
        # x shape: [B, T, D]
        B, T, _ = x.shape

        pos_ratio_clamped = torch.clamp(self.pos_ratio, 0.0, 1.0)
        mixed_pos = (1 - pos_ratio_clamped) * self.fixed_pos_encoding[:, :T] + pos_ratio_clamped * self.pos_embedding[:, :T]

        pos_embed = mixed_pos.expand(B, -1, -1)

        x = x + pos_embed

        x = x.permute(1, 0, 2) # [T, B, D]

        attn_output, _ = self.attention(x, x, x)

        attn_output = attn_output.permute(1, 0, 2)

        scaled_output = attn_output * self.scale
        return scaled_output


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


class TokenScaler(nn.Module):
    def __init__(self, num_tokens, init_value=0.0):
        super(TokenScaler, self).__init__()
        self.scale_factors = nn.Parameter(torch.ones(1, num_tokens, 1) * init_value)
        self.activation = nn.PReLU()

    def forward(self, x):
        # x shape: [B, N, D]
        B, _, D = x.shape
        scale_factors = self.activation(self.scale_factors).expand(B, -1, D)
        scaled_x = x * scale_factors
        return scaled_x


class LocalPrompt(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=576):
        super().__init__()
        self.kernel_spatial = 11
        self.kernel_temporal = 3
        self.kernel = (self.kernel_temporal, self.kernel_spatial, self.kernel_spatial)
        self.padding = (int((self.kernel_temporal - 1) / 2), int((self.kernel_spatial - 1) / 2), int((self.kernel_spatial - 1) / 2))

        self.img_size = img_size
        self.embed_dim = embed_dim

        hid_dim_1 = 9
        hid_dim_2 = 9
        hid_dim_3 = 16
        hid_dim_l1 = 16

        self.Conv = nn.Sequential(
            nn.Conv3d(3, hid_dim_1, kernel_size=self.kernel, stride=1, padding=self.padding),
            nn.Conv3d(hid_dim_1, hid_dim_1, kernel_size=self.kernel, stride=1, padding=self.padding),
            nn.PReLU(),
            nn.Conv3d(hid_dim_1, hid_dim_2, kernel_size=self.kernel, stride=1, padding=self.padding),
            nn.PReLU(),
            nn.Conv3d(hid_dim_2, hid_dim_3, kernel_size=self.kernel, stride=1, padding=self.padding),
        )

        self.MLP = nn.Sequential(
            nn.Linear(hid_dim_3, hid_dim_l1),
            nn.PReLU(),
            nn.Linear(hid_dim_l1, 3),
        )

        self.dropout1 = nn.Dropout()
        self.dropout2 = nn.Dropout()

        self.cal_kernel_temporal = 3
        self.cal_kernel_spatial = 11
        self.cal_padding = (int((self.cal_kernel_temporal - 1) / 2), 
                           int((self.cal_kernel_spatial - 1) / 2), 
                           int((self.cal_kernel_spatial - 1) / 2))
        self.Cal_Net = nn.Conv3d(3, 1, kernel_size=(self.cal_kernel_temporal, 
                                                    self.cal_kernel_spatial, 
                                                    self.cal_kernel_spatial), 
                                stride=1, padding=self.cal_padding)

        self.patch_size = patch_size
        self.patch_count = self.img_size // self.patch_size
        self.eta = 6
        
    def forward(self, x):
        # torch.Size([16, 8, 3, 224, 224]) 
        # print(x.shape)
        B, T, C, W, H = x.shape

        # 将x的第2和第3个维度交换
        prompt = x.permute(0, 2, 1, 3, 4)
        # torch.Size([16, 3, 8, 224, 224])
        # print(prompt.shape)

        prompt = self.Conv(prompt)
        # torch.Size([16, 16, 8, 224, 224])

        prompt = self.dropout1(prompt)
        # print(prompt.shape)
        prompt = prompt.permute(0, 2, 3, 4, 1)
        # torch.Size([16, 8, 224, 224, 16]) 
        # print(prompt.shape)

        prompt = self.MLP(prompt)
        # torch.Size([16, 8, 224, 224, 3])

        prompt = self.dropout2(prompt)
        # print(prompt.shape)
        prompt = prompt.permute(0, 1, 4, 2, 3)
        # torch.Size([16, 8, 3, 224, 224]) 
        # print(prompt.shape)
        prompt = self.dropout2(prompt)
        mask = self.get_mask(x)
        return x + prompt * 0.05 + prompt * mask * 0.05
    
    def get_mask(self, x):
        B, T, C, W, H = x.shape
        self.B, self.T = B, T
        x = x.permute(0, 2, 1, 3, 4)
        # torch.Size([16, 3, 8, 224, 224])
        x = self.Cal_Net(x)

        # torch.Size([16, 1, 8, 224, 224])
        # 将x的第二个维度去掉
        x = x.squeeze(1)
        # torch.Size([16, 8, 224, 224])
        # 根据网络输出来计算每帧每个 16*16 patch的变化程度，需要先将 x 按 patch 进行划分
        x = x.reshape(B, T, self.patch_size, self.patch_count, self.patch_size, self.patch_count)
        x = x.mean(dim=(2, 4))
        # torch.Size([16, 8, 14, 14])
        # 将每帧中大小为前10%的patch的值设为1，其余为0，不要改变元素的位置
        # 首先找到每帧划分的数值
        bar = x.reshape(B, T, -1)
        # torch.Size([16, 8, 196])
        bar = bar.sort(dim=2, descending=True)[0]
        # torch.Size([16, 8, 196])
        bar = bar[:, :, self.eta]
        # torch.Size([16, 8])
        # 将每帧中大于bar的值设为1，其余为0
        x = x > bar.unsqueeze(2).unsqueeze(3)
        # torch.Size([16, 8, 14, 14])

        # 将x再恢复为224*224
        x = x.unsqueeze(2).unsqueeze(4)
        # torch.Size([16, 8, 1, 14, 1, 14])
        x = x.repeat(1, 1, self.patch_size, 1, self.patch_size, 1)
        # torch.Size([16, 8, 16, 14, 16, 14])
        x = x.reshape(B, T, self.img_size, self.img_size)
        # torch.Size([16, 8, 224, 224])
        # 扩展为3通道
        x = x.unsqueeze(2)
        # torch.Size([16, 8, 1, 224, 224])
        # 复制3个通道
        x = x.repeat(1, 1, 3, 1, 1)
        # torch.Size([16, 8, 3, 224, 224])
        return x


def allocate_prompt(tensor : torch.Tensor, total_prompts, min_prompts_per_frame=0, training=True) -> torch.Tensor :
    B, C, T, H, W = tensor.shape

    frame_changes = torch.zeros((B, T), device=tensor.device)

    for b in range(B):
        frame_changes[b, 0] = 0.5

        for t in range(1, T):
            current_frame = tensor[b, :, t, :, :]
            previous_frame = tensor[b, :, t - 1, :, :]

            current_frame_np = current_frame.float().cpu().numpy()
            previous_frame_np = previous_frame.float().cpu().numpy()

            data_range = max(current_frame_np.max(), previous_frame_np.max()) - min(current_frame_np.min(), previous_frame_np.min())

            ssim_score = ssim(current_frame_np, previous_frame_np, channel_axis=0, data_range=data_range)
            ssim_diff = 1.0 - (ssim_score + 1.0) / 2.0

            frame_changes[b, t] = ssim_diff

    if training:
        noise = torch.rand_like(frame_changes) * 0.1
        frame_changes = frame_changes * 0.9 + noise

    remaining_prompts = total_prompts - T * min_prompts_per_frame

    if remaining_prompts <= 0:

        prompts_per_frame = torch.ones((B, T), device=tensor.device) * (total_prompts / T)
        prompts_per_frame = torch.floor(prompts_per_frame).int()

        extra = total_prompts - prompts_per_frame.sum(dim=1, keepdim=True)
        for b in range(B):
            for i in range(extra[b, 0].item()):
                prompts_per_frame[b, i] += 1
    else:
        normalized_changes = frame_changes / (torch.sum(frame_changes, dim=1, keepdim=True) + 1e-8)
        extra_prompts = normalized_changes * remaining_prompts

        prompts_per_frame = min_prompts_per_frame + extra_prompts
        prompts_per_frame = torch.floor(prompts_per_frame).int()

        allocated = min_prompts_per_frame * T + prompts_per_frame.sum(dim=1, keepdim=True) - min_prompts_per_frame * T
        extra = total_prompts - allocated

        for b in range(B):
            if extra[b, 0] > 0:
                _, indices = torch.sort(frame_changes[b], descending=True)
                for i in range(min(extra[b, 0].item(), T)):
                    prompts_per_frame[b, indices[i]] += 1

    prompt_offsets = torch.zeros((B, T + 1), dtype=torch.int64, device=tensor.device)

    for b in range(B):
        for t in range(T):
            prompt_offsets[b, t + 1] = prompt_offsets[b, t] + prompts_per_frame[b, t]

    return prompt_offsets


def allocate_prompt_optimized(tensor: torch.Tensor, total_prompts, min_prompts_per_frame=0, training=True) -> torch.Tensor:
    B, C, T, H, W = tensor.shape

    frame_changes = torch.zeros((B, T), device=tensor.device)
    frame_changes[:, 0] = 0.5

    if T > 1:
        current_frames = tensor[:, :, 1 : T, :, :]  # [B, C, T - 1, H, W]
        previous_frames = tensor[:, :, 0 : T - 1, :, :]  # [B, C, T - 1, H, W]

        current_flat = current_frames.reshape(B * (T - 1), C, H, W)
        previous_flat = previous_frames.reshape(B * (T - 1), C, H, W)

        ssim_diffs = batch_ssim_diff(current_flat, previous_flat)

        with torch.no_grad():
            ssim_diffs = torch.nan_to_num(ssim_diffs, nan=0.5, posinf=1.0, neginf=0.0)

            ssim_diffs = torch.clamp(ssim_diffs, 0.1, 0.9)

            if ssim_diffs.numel() > 1:
                sorted_vals, _ = torch.sort(ssim_diffs)
                ranks = torch.linspace(0.1, 0.9, steps=sorted_vals.numel(), device=sorted_vals.device)

                mapping = dict(zip(sorted_vals.tolist(), ranks.tolist()))

                ssim_cpu = ssim_diffs.cpu()
                uniform_diffs = torch.tensor([mapping[val] for val in ssim_cpu.tolist()], 
                                            device=ssim_diffs.device)
                ssim_diffs = uniform_diffs

        ssim_diffs = ssim_diffs.reshape(B, T - 1)

        frame_changes[:, 1:] = ssim_diffs

    if training:
        noise = torch.rand_like(frame_changes, device=tensor.device) * 0.1
        frame_changes = frame_changes * 0.9 + noise

    remaining_prompts = total_prompts - T * min_prompts_per_frame

    if remaining_prompts <= 0:
        prompts_per_frame = torch.full((B, T), total_prompts // T, device=tensor.device)

        remainder = total_prompts - (total_prompts // T) * T
        if remainder > 0:
            indices = torch.arange(remainder, device=tensor.device)
            batch_indices = torch.arange(B, device=tensor.device).unsqueeze(1)
            prompts_per_frame[batch_indices, indices] += 1
    else:
        sum_changes = torch.sum(frame_changes, dim=1, keepdim=True)
        normalized_changes = frame_changes / (sum_changes + 1e-8)

        extra_prompts = normalized_changes * remaining_prompts
        prompts_per_frame = min_prompts_per_frame + extra_prompts.floor().int()

        allocated = torch.sum(prompts_per_frame, dim=1, keepdim=True)
        extra = total_prompts - allocated

        for b in range(B):
            if extra[b, 0] > 0:
                _, indices = torch.sort(frame_changes[b], descending=True)
                extra_count = min(extra[b, 0].item(), T)
                prompts_per_frame[b, indices[:extra_count]] += 1

    prompts_per_frame_cumsum = torch.cumsum(prompts_per_frame, dim=1)

    prompt_offsets = torch.zeros((B, T + 1), dtype=torch.int64, device=tensor.device)
    prompt_offsets[:, 1:] = prompts_per_frame_cumsum

    return prompt_offsets


def batch_ssim_diff(current_frames, previous_frames):

    import kornia.metrics as metrics
    
    with torch.no_grad():
        min_vals_current = current_frames.reshape(current_frames.shape[0], -1).min(dim=1)[0]
        max_vals_current = current_frames.reshape(current_frames.shape[0], -1).max(dim=1)[0]
        
        min_vals_prev = previous_frames.reshape(previous_frames.shape[0], -1).min(dim=1)[0]
        max_vals_prev = previous_frames.reshape(previous_frames.shape[0], -1).max(dim=1)[0]

        global_min = torch.min(
            torch.min(min_vals_current),
            torch.min(min_vals_prev)
        ).item()
        
        global_max = torch.max(
            torch.max(max_vals_current),
            torch.max(max_vals_prev)
        ).item()

        data_range = float(global_max - global_min)

        if data_range < 1e-6:
            data_range = 1.0

        if current_frames.shape[1] == 1:
            current_frames = current_frames.repeat(1, 3, 1, 1)
            previous_frames = previous_frames.repeat(1, 3, 1, 1)

        ssim_values = metrics.ssim(
            current_frames, 
            previous_frames,
            window_size=5,
            max_val=data_range
        )

        ssim_diffs = 1.0 - (ssim_values.mean(dim=[1, 2, 3]) + 1.0) / 2.0

        return ssim_diffs


def allocate_prompt_optimized_simple(tensor: torch.Tensor, total_prompts, min_prompts_per_frame=0, training=True) -> torch.Tensor:
    B, C, T, H, W = tensor.shape

    frame_changes = torch.zeros((B, T), device=tensor.device)
    frame_changes[:, 0] = 0.5

    if T > 1:
        current_frames = tensor[:, :, 1 : T, :, :]  # [B, C, T - 1, H, W]
        previous_frames = tensor[:, :, 0 : T - 1, :, :]  # [B, C, T - 1, H, W]

        current_flat = current_frames.reshape(B * (T - 1), C, H, W)
        previous_flat = previous_frames.reshape(B * (T - 1), C, H, W)

        with torch.no_grad():
            diffs = torch.abs(current_flat - previous_flat).mean(dim=[1, 2, 3])

            if diffs.numel() > 1:
                min_diff = diffs.min()
                max_diff = diffs.max()
                if max_diff > min_diff:
                    norm_diffs = 0.2 + 0.6 * (diffs - min_diff) / (max_diff - min_diff)
                else:
                    norm_diffs = torch.ones_like(diffs) * 0.5
            else:
                norm_diffs = torch.ones_like(diffs) * 0.5

        ssim_diffs = norm_diffs.reshape(B, T - 1)

        frame_changes[:, 1:] = ssim_diffs

    if training:
        noise = torch.rand_like(frame_changes, device=tensor.device) * 0.1
        frame_changes = frame_changes * 0.9 + noise

    remaining_prompts = total_prompts - T * min_prompts_per_frame

    if remaining_prompts <= 0:
        prompts_per_frame = torch.full((B, T), total_prompts // T, device=tensor.device)

        remainder = total_prompts - (total_prompts // T) * T
        if remainder > 0:
            indices = torch.arange(remainder, device=tensor.device)
            batch_indices = torch.arange(B, device=tensor.device).unsqueeze(1)
            prompts_per_frame[batch_indices, indices] += 1
    else:
        sum_changes = torch.sum(frame_changes, dim=1, keepdim=True)
        normalized_changes = frame_changes / (sum_changes + 1e-8)

        extra_prompts = normalized_changes * remaining_prompts
        prompts_per_frame = min_prompts_per_frame + extra_prompts.floor().int()

        allocated = torch.sum(prompts_per_frame, dim=1, keepdim=True)
        extra = total_prompts - allocated

        for b in range(B):
            if extra[b, 0] > 0:
                _, indices = torch.sort(frame_changes[b], descending=True)
                extra_count = min(extra[b, 0].item(), T)
                prompts_per_frame[b, indices[:extra_count]] += 1

    prompts_per_frame_cumsum = torch.cumsum(prompts_per_frame, dim=1)

    prompt_offsets = torch.zeros((B, T + 1), dtype=torch.int64, device=tensor.device)
    prompt_offsets[:, 1:] = prompts_per_frame_cumsum

    return prompt_offsets

