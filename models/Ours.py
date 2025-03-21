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
