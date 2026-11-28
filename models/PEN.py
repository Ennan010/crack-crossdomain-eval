"""PEN: Progressive-Expansion Neuron block

改编自 U-PEN Mamba (MIT License):
    https://github.com/MAIN-Lab/UPEN_Mamba

与原始实现的差异见文件头说明。
"""

import torch
import torch.nn as nn


class ProgressiveExpansionQKV(nn.Module):
    """用 arctan(x) 的泰勒展开构造 Q/K/V

    原论文用三阶多项式近似 arctan：
        p1 = x
        p2 = x - x^2/2
        p3 = x - x^2/2 + x^3/3
    不同阶数提供"渐进扩张"的非线性表达能力。
    """

    def __init__(self, in_channels, out_channels, expand_type=1):
        super().__init__()
        self.expand_type = expand_type
        self.conv_q = nn.Conv2d(in_channels, out_channels, 1)
        self.conv_k = nn.Conv2d(in_channels, out_channels, 1)
        self.conv_v = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        if self.expand_type == 1:
            p1 = x
            p2 = x - (x ** 2) / 2
            p3 = x - (x ** 2) / 2 + (x ** 3) / 3
        else:
            p1 = x
            p2 = -(x ** 2) / 2
            p3 = (x ** 3) / 3
        return self.conv_q(p1), self.conv_k(p2), self.conv_v(p3)


class PENBlock(nn.Module):
    """渐进扩张神经元块（输入输出维度不变，可替换 GBC）"""

    def __init__(self, channels, mid_ratio=4, norm_groups=32):
        super().__init__()
        mid = max(8, channels // mid_ratio)
        self.norm = nn.GroupNorm(min(norm_groups, channels), channels)
        self.reduce = nn.Conv2d(channels, mid, 1, bias=False)

        self.pe = ProgressiveExpansionQKV(mid, mid, expand_type=1)

        # 用 q/k 生成空间门控（原版丢弃了 q/k）
        self.gate = nn.Sequential(
            nn.Conv2d(mid * 2, mid, 1, bias=False),
            nn.GroupNorm(min(norm_groups, mid), mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 1, 1),
            nn.Sigmoid(),
        )
        self.out = nn.Conv2d(mid, channels, 1, bias=False)

    def forward(self, x):
        h = self.reduce(self.norm(x))
        q, k, v = self.pe(h)
        w = self.gate(torch.cat([q, k], dim=1))
        return x + self.out(v * w)
