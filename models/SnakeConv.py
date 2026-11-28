"""
DSVM-Net: Dynamic Snake 卷积模块

设计要点
--------
1. 与原版 BottConv 严格同构： 1x1 -> depthwise(变体) -> 1x1
   唯一差别是把固定的 k x k 深度卷积换成"路径可学习的条带采样"。
2. 采样路径由输入自身预测偏移，并沿核方向累积，保证采样点连成一条连续曲线。
3. 偏移层初始化为 0 —— 训练起点**严格等价于普通条带卷积**，
   效果提升只能来自学到的弯曲，可归因、好写消融。

参考: SnakeConvNet, "Dynamic Snake Convolution based on Topological Geometric
     Constraints for Tubular Structure Segmentation", ICCV 2023.
"""

import torch
import torch.nn as nn
from torchvision.ops import deform_conv2d


class SnakeConv2d(nn.Module):
    """单方向的动态蛇形条带卷积（horizontal: 1xk, vertical: kx1）。

    groups=1，偏移在通道间共享，因此偏移张量只有 2k 个通道，显存开销极小。
    """

    def __init__(self, channels, k=9, vertical=False, bias=False, scope=1.5):
        super().__init__()
        assert k % 2 == 1, "k 必须为奇数，以保证中心锚点存在"
        self.k = k
        self.vertical = vertical
        self.scope = scope

        kh, kw = (k, 1) if vertical else (1, k)
        self.weight = nn.Parameter(torch.empty(channels, channels, kh, kw))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(channels)) if bias else None
        self.padding = (k // 2, 0) if vertical else (0, k // 2)

        # 偏移预测头：轻量深度可分离卷积 + 1x1，输出 2k 个偏移量
        self.offset = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, 2 * k, 1, bias=True),
        )
        # 零初始化 -> 初始偏移为 0 -> 起点等价于普通条带卷积
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)

    def forward(self, x):
        b, _, h, w = x.shape
        k = self.k

        off = self.offset(x).view(b, 2, k, h, w)
        dy_raw, dx_raw = off[:, 0], off[:, 1]

        # 沿核方向累积并减去中心点，使曲线锚定在中心、两端可自由弯曲
        def cumulative(d):
            c = torch.cumsum(d, dim=1)
            return c - c[:, k // 2: k // 2 + 1]

        dy = cumulative(dy_raw).clamp(-self.scope, self.scope)
        dx = cumulative(dx_raw).clamp(-self.scope, self.scope)

        # deform_conv2d 的偏移顺序: 每个采样点 (dy, dx) 交替排列
        offsets = torch.stack([dy, dx], dim=2).reshape(b, 2 * k, h, w)

        return deform_conv2d(
            x, offsets, self.weight, self.bias,
            stride=(1, 1), padding=self.padding,
        )


class BottSnakeConv(nn.Module):
    """BottConv 的蛇形版本： 1x1 降维 -> 横蛇 -> 纵蛇 -> 1x1 升维。"""

    def __init__(self, in_channels, out_channels, mid_channels, k=9,
                 stride=1, padding=0, bias=True):
        super().__init__()
        assert stride == 1 and padding == 0, "本实现固定 stride=1 / padding=0"
        self.pointwise_1 = nn.Conv2d(in_channels, mid_channels, 1, bias=bias)
        self.snake_h = SnakeConv2d(mid_channels, k, vertical=False)
        self.snake_v = SnakeConv2d(mid_channels, k, vertical=True)
        self.pointwise_2 = nn.Conv2d(mid_channels, out_channels, 1, bias=False)

    def forward(self, x):
        x = self.pointwise_1(x)
        x = self.snake_h(x)
        x = self.snake_v(x)
        return self.pointwise_2(x)


def get_norm_layer(norm_type, channels, num_groups):
    if norm_type == "GN":
        return nn.GroupNorm(num_groups=max(1, num_groups), num_channels=channels)
    return nn.InstanceNorm3d(channels)


class SnakeConv(nn.Module):
    """GBC 的蛇形替代版：模块结构与 GBC 完全一致，仅 block1/2 换成蛇形卷积。

    block1/2: BottSnakeConv(k=9)  —— 替代原 3x3 depthwise
    block3/4: 1x1 卷积，保持原样
    """

    def __init__(self, in_channels, norm_type="GN", k=9):
        super().__init__()
        self.block1 = nn.Sequential(
            BottSnakeConv(in_channels, in_channels, in_channels // 8, k=k),
            get_norm_layer(norm_type, in_channels, in_channels // 16),
            nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            BottSnakeConv(in_channels, in_channels, in_channels // 8, k=k),
            get_norm_layer(norm_type, in_channels, in_channels // 16),
            nn.ReLU(),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, 1, bias=True),
            nn.Conv2d(in_channels // 8, in_channels, 1, bias=False),
            get_norm_layer(norm_type, in_channels, in_channels // 16),
            nn.ReLU(),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, 1, bias=True),
            nn.Conv2d(in_channels // 8, in_channels, 1, bias=False),
            get_norm_layer(norm_type, in_channels, 16),
            nn.ReLU(),
        )

    def forward(self, x):
        residual = x
        x1 = self.block2(self.block1(x))
        x2 = self.block3(x)
        x = x1 * x2
        x = self.block4(x)
        return x + residual
