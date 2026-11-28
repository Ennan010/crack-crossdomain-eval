'''
Author: Hui Liu
Github: https://github.com/Karl1109
Email: liuhui@ieee.org
'''

import torch.nn as nn
import torch
from models.GBC import GBC, BottConv
from models.DySample import DySample

class MLP(nn.Module):
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = self.proj(x)
        return x

class EdgeAuxHead(nn.Module):
    """边缘辅助头：从融合特征预测边界，仅训练时使用（推理可丢弃）"""

    def __init__(self, in_ch):
        super().__init__()
        mid = max(16, in_ch // 4)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.GroupNorm(max(1, mid // 16), mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, 1, 1),
        )

    def forward(self, x):
        return self.conv(x)


class KANHead(nn.Module):
    """KAN 风格输出头（Fourier 基）

        y = f + s * silu(f) + sum_k c_k * sin(k*pi*f)

    正弦基是可学习一元函数的 Fourier 展开，等价于 KAN 的样条基思路，
    但实现更稳、无节点越界问题。
    """

    def __init__(self, in_ch, num_basis=8):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, 1, 1)
        self.coef = nn.Parameter(torch.zeros(num_basis))
        self.base_scale = nn.Parameter(torch.ones(1))
        self.register_buffer("freq", torch.arange(1, num_basis + 1).float() * 3.14159265)

    def forward(self, x):
        f = self.proj(x)
        s = torch.sin(f.unsqueeze(-1) * self.freq) * self.coef
        return f + self.base_scale * torch.nn.functional.silu(f) + s.sum(-1)


class MFS(nn.Module):
    def __init__(self, embedding_dim):
        super(MFS, self).__init__()

        self.embedding_dim = embedding_dim
        self.linear_c4 = MLP(input_dim=128, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=64, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=32, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=16, embed_dim=embedding_dim)
        self.GBC_C = GBC(embedding_dim*4)
        self.GBC_8 = GBC(8, norm_type='IN')
        self.GN_C = nn.GroupNorm(num_channels=embedding_dim*4, num_groups=embedding_dim*4//16)
        self.linear_fuse = BottConv(embedding_dim*4, embedding_dim, embedding_dim//8, kernel_size=1, padding=0, stride=1)

        self.linear_pred = BottConv(embedding_dim, 1, 1, kernel_size=1)
        self.linear_pred_1 = nn.Conv2d(1, 1, kernel_size=1)
        self.dropout = nn.Dropout(p=0.1)

        self.DySample_C_2 = DySample(embedding_dim, scale=2)
        self.DySample_C_4 = DySample(embedding_dim, scale=4)
        self.DySample_C_8 = DySample(embedding_dim, scale=8)

    def forward(self, inputs):
        c4, c3, c2, c1 = inputs
        b, c, h, w = c4.shape
        out_c4 = self.linear_c4(c4.reshape(b, c, h*w).permute(0, 2, 1)).permute(0, 2, 1).reshape(b, self.embedding_dim, h, w)
        out_c4 = self.DySample_C_8(out_c4)

        b, c, h, w = c3.shape
        out_c3 = self.linear_c3(c3.reshape(b, c, h*w).permute(0, 2, 1)).permute(0, 2, 1).reshape(b, self.embedding_dim, h, w)
        out_c3 = self.DySample_C_4(out_c3)

        b, c, h, w = c2.shape
        out_c2 = self.linear_c2(c2.reshape(b, c, h*w).permute(0, 2, 1)).permute(0, 2, 1).reshape(b, self.embedding_dim, h, w)
        out_c2 = self.DySample_C_2(out_c2)

        b, c, h, w = c1.shape
        out_c1 = self.linear_c1(c1.reshape(b, c, h*w).permute(0, 2, 1)).permute(0, 2, 1).reshape(b, self.embedding_dim, h, w)

        out_c = self.GBC_C(torch.cat([out_c4, out_c3, out_c2, out_c1], dim=1))
        self._last_feat = out_c          # 融合前特征，供边缘辅助头使用
        out_c = self.linear_fuse(out_c)

        out_c = self.dropout(out_c)
        x = self.linear_pred_1(self.linear_pred(out_c))

        return x
