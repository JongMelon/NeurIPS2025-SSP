import torch
import torch.nn as nn

class TemporalPrompt_3(nn.Module):
    def __init__(self, args=None, img_size=224, patch_size=16, embed_dim=576):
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

        self.InterFramePrompt = self.init_InterFramePrompt(args)
        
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
        # 根据网络输出来计算每帧每个32*32patch的变化程度，需要先将x按patch进行划分
        x = x.reshape(B, T, self.patch_size, self.patch_count, self.patch_size, self.patch_count)
        x = x.mean(dim=(2, 4))
        # torch.Size([16, 8, 7, 7])
        # 将每帧中大小为前10%的patch的值设为1，其余为0，不要改变元素的位置
        # 首先找到每帧划分的数值
        bar = x.reshape(B, T, -1)
        # torch.Size([16, 8, 49])
        bar = bar.sort(dim=2, descending=True)[0]
        # torch.Size([16, 8, 49])
        bar = bar[:, :, self.eta]
        # torch.Size([16, 8])
        # 将每帧中大于bar的值设为1，其余为0
        x = x > bar.unsqueeze(2).unsqueeze(3)
        # torch.Size([16, 8, 7, 7])
        self.mask = x
        # 将x再恢复为224*224
        x = x.unsqueeze(2).unsqueeze(4)
        # torch.Size([16, 8, 1, 7, 1, 7])
        x = x.repeat(1, 1, self.patch_size, 1, self.patch_size, 1)
        # torch.Size([16, 8, 32, 7, 32, 7])
        x = x.reshape(B, T, self.img_size, self.img_size)
        # torch.Size([16, 8, 224, 224])
        # 扩展为3通道
        x = x.unsqueeze(2)
        # torch.Size([16, 8, 1, 224, 224])
        # 复制3个通道
        x = x.repeat(1, 1, 3, 1, 1)
        # torch.Size([16, 8, 3, 224, 224])
        return x
    
    def init_InterFramePrompt(self, args):
        # 传入参数得到我们需要的多注意力头
        self.Attention = nn.MultiheadAttention(embed_dim = self.embed_dim, num_heads = 8)
        kernel_temporal = 1 #时间维度
        kernel_token = 15
        kernel_hid = 25
        kernel = (kernel_temporal, kernel_token, kernel_hid)
        padding = (int((kernel_temporal - 1) / 2), int((kernel_token - 1) / 2), int((kernel_hid - 1) / 2))
        hid_dim_1 = 9
        hid_dim_l1 = 16

        self.InterConv = nn.Sequential(
            nn.Conv3d(1, hid_dim_1, kernel_size=kernel, stride=1, padding=padding),
            nn.PReLU(),
            nn.Conv3d(hid_dim_1, 1, kernel_size=kernel, stride=1, padding=padding),
        )

        total_patches = self.patch_count * self.patch_count

        self.InterMLP = nn.Sequential(
            nn.Linear(total_patches, 16),
            nn.PReLU(),
            nn.Linear(16, 4),
        )

        self.cal_inter_kernel = (3, 11, 11)
        self.cal_inter_padding = tuple(int((k - 1) / 2) for k in self.cal_inter_kernel)
        self.Cal_Net_Inter = nn.Conv3d(1, 1, kernel_size=self.cal_inter_kernel, 
                                    stride=1, padding=self.cal_inter_padding)
        
    def get_mask_Inter(self, x, frame_idx):
        # torch.Size([16, 1, 8, 49, 576])
        x = self.Cal_Net_Inter(x)

        # torch.Size([16, 1, 8, 49, 576])
        # 将x的第二个维度去掉
        x = x.squeeze(1)
        # torch.Size([16, 8, 49, 576])
        # mask torch.Size([16, 8, 7, 7])
        mask_tmp = self.mask.reshape(self.B, self.T, -1)
        mask_tmp = mask_tmp[:, frame_idx : frame_idx + 2, :]
        # torch.Size([16, 8, 49])
        # 增加一个维度
        mask_tmp = mask_tmp.unsqueeze(3)
        # torch.Size([16, 8, 49, 1])
        x = x + x * mask_tmp

        # 将后两个维度求均值
        x = x.mean(dim=(2, 3))

        # torch.Size([16, 8, 1)
        # 进行归一化
        x = (x - x.min()) / (x.max() - x.min())

        return x

    
    def get_inter_frame_prompt(self, x, frame_idx):
        # print(x.shape)
        # torch.Size([128, 50, 576])
        # BT, L, D = x.shape

        # x = x.reshape(self.B, self.T, L, D)

        B, T, L, D = x.shape

        x = x[:, :, 1:, :]
        x = x.reshape(B, -1, D)
        x = x.permute(1, 0, 2)

        # torch.Size([8*49, 16, 576])
        x = self.Attention(x, x, x)[0]

        x = x.permute(1, 0, 2)
        # torch.Size([16, 8*49, 576])
        x = x.reshape(B, T, -1, D)
        # torch.Size([16, 8, 49, 576])
        # 给x添加第一个维度
        x = x.unsqueeze(1)
        # torch.Size([16, 1, 8, 49, 576])
        mask = self.get_mask_Inter(x, frame_idx)

        x = self.InterConv(x)

        # torch.Size([16, 1, 8, 49, 576])

        x = x.squeeze(1)
        # torch.Size([16, 8, 49, 576])
        # 将x的3和4维度交换
        x = x.permute(0, 1, 3, 2)
        # torch.Size([16, 8, 576, 49])

        x = self.InterMLP(x)
        # torch.Size([16, 8, 576, 4])

        x = x.permute(0, 1, 3, 2)
        # torch.Size([16, 8, 4, 576])
        # 给mask增加最后一个维度
        # print(mask.shape)
        mask = mask.unsqueeze(2).unsqueeze(3)
        # print(mask.shape)
        # torch.Size([16, 8, 4, 1])
        x = x + x * mask

        # 将x的2和3维度合并
        x = x.reshape(B, -1, D)
        # torch.Size([16, 32, 576])
        # 增加第一个维度
        x = x.unsqueeze(0)
        # torch.Size([1, 16, 32, 576])
        #x = x.repeat(T, 1, 1, 1)
        # torch.Size([8, 16, T*4, 576])
        return x * 0.05

class LocalPrompt_no_mask(nn.Module):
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

        return x + prompt * 0.05


