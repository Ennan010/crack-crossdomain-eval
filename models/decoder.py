
import torch
from torch import nn
from mmcls.SAVSS_dev.models.SAVSS.SAVSS import SAVSS
from models.MFS import MFS, EdgeAuxHead, KANHead


# 修改第12-16行，改为：
import sys
import os



# 导入对比模型
try:
    from CompareModels.DeepCrack import DeepCrackNet, define_deepcrack
    from CompareModels.Unet import UNet, define_unet
    from CompareModels.CrackFormer import crackformer, define_crackformer
    from CompareModels.DTrCNet import CTCNet
    from CompareModels.SimCrack import SegPMIUNet
    from CompareModels.FPHBN import FPHBNNet, define_fphbn
    from CompareModels.CTCrackSeg import TransMUNet
    from CompareModels.networks import init_net
    from CompareModels.MambaIR_main import define_mambair
    from CompareModels.MambaIRv2_main import define_mambairv2
    from CompareModels.CSmamba import define_csmamba
except ImportError:
    pass

class Decoder(nn.Module):
    def __init__(self, backbone, args=None):
        super().__init__()
        self.args = args
        self.backbone = backbone
        self.MFS = MFS(8)
        self.edge_aux = bool(getattr(args, 'edge_aux', False))
        self.kan_head = bool(getattr(args, 'kan_head', False))
        if self.edge_aux:
            self.edge_head = EdgeAuxHead(32)
        if self.kan_head:
            self.MFS.linear_pred_1 = KANHead(1)
            print('[Decoder] 已启用 KAN 输出头')

    def forward(self, samples):
        outs_SAVSS = self.backbone(samples)
        out = self.MFS(outs_SAVSS)

        if self.edge_aux:
            return out, self.edge_head(self.MFS._last_feat)
        return out

class DiceLoss(nn.Module):
    def __init__(self, smooth=1., dims=(-2, -1)):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.dims = dims

    def forward(self, x, y):
        tp = (x * y).sum(self.dims)
        fp = (x * (1 - y)).sum(self.dims)
        fn = ((1 - x) * y).sum(self.dims)
        dc = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth)
        dc = dc.mean()

        return 1 - dc

# ==================== clDice 拓扑损失 ====================
# 核心思想：分别对预测和标签提取"软骨架"，用骨架上的重合度约束连通性。
# 对裂缝/血管这类细长结构，普通 Dice 对"断开"几乎不惩罚，clDice 会。

def _soft_erode(img):
    if img.dim() == 4:
        p1 = -torch.nn.functional.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
        p2 = -torch.nn.functional.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
        return torch.min(p1, p2)
    raise ValueError("expect 4D tensor")


def _soft_dilate(img):
    return torch.nn.functional.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def _soft_skel(img, iters):
    img1 = _soft_open(img)
    skel = torch.relu(img - img1)
    for _ in range(iters):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = torch.relu(img - img1)
        skel = skel + torch.relu(delta - skel * delta)
    return skel


def cl_dice_loss(pred_prob, target, iters=8, smooth=1.0):
    """pred_prob: [B,1,H,W] 概率; target: [B,1,H,W] 0/1"""
    skel_pred = _soft_skel(pred_prob, iters)
    skel_true = _soft_skel(target.float(), iters)

    tprec = (torch.sum(skel_pred * target) + smooth) / (torch.sum(skel_pred) + smooth)
    tsens = (torch.sum(skel_true * pred_prob) + smooth) / (torch.sum(skel_true) + smooth)
    cl = 2.0 * tprec * tsens / (tprec + tsens + 1e-8)
    return 1.0 - cl


# ==================== 瓶颈感知加权（BAW） ====================
def bottleneck_weight(y_true, beta=0.5, gamma=0.5):
    """按"细"和"小连通域"给前景加倍权重，返回 [B,1,H,W] 的权重图（均值≈1）。"""
    import cv2
    import numpy as np

    ws = []
    for b in range(y_true.shape[0]):
        t = (y_true[b, 0].detach().cpu().numpy() > 0.5).astype(np.uint8)
        w = np.ones_like(t, dtype=np.float32)
        if t.sum() == 0:
            ws.append(w)
            continue

        # 1) 局部半宽：距离变换，值越小说明越细
        dist = cv2.distanceTransform(t, cv2.DIST_L2, 3)
        thin = 1.0 / np.power(dist + 1.0, beta)

        # 2) 连通域面积：小连通域（易被忽略的碎片）权重更高
        n, labels, stats, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
        mean_area = max(areas.mean(), 1.0)
        size_w = np.ones_like(t, dtype=np.float32)
        for k in range(1, n):
            m = labels == k
            size_w[m] = np.power(mean_area / max(stats[k, cv2.CC_STAT_AREA], 1.0), gamma)

        fg = t > 0
        w = np.where(fg, thin * size_w, 1.0).astype(np.float32)
        # 按前景自身均值归一化：细裂缝权重>1，粗区域<1，背景保持1
        fg_mean = max(float(w[fg].mean()), 1e-6)
        w[fg] = w[fg] / fg_mean
        ws.append(w)

    return torch.from_numpy(np.stack(ws)[:, None]).to(y_true.device).float()


class bce_dice(nn.Module):
    def __init__(self, args):
        super(bce_dice, self).__init__()
        self.bce_fn = nn.BCEWithLogitsLoss()
        self.dice_fn = DiceLoss()
        self.args = args
        self.cli_weight = float(getattr(args, 'cli_weight', 0.0))
        self.cli_iters = int(getattr(args, 'cli_iters', 8))
        self.cli_downsample = int(getattr(args, 'cli_downsample', 4))
        self.baw_weight = float(getattr(args, 'baw_weight', 0.0))
        self.baw_beta = float(getattr(args, 'baw_beta', 0.5))
        self.baw_gamma = float(getattr(args, 'baw_gamma', 0.5))

    def forward(self, y_pred, y_true):
        if self.baw_weight > 0:
            # 瓶颈加权 BCE：梯度向细/小区域倾斜
            w = bottleneck_weight(y_true, self.baw_beta, self.baw_gamma)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                y_pred, y_true.float(), weight=w, reduction="mean")
        else:
            bce = self.bce_fn(y_pred, y_true)
        prob = y_pred.sigmoid()
        dice = self.dice_fn(prob, y_true)
        loss = self.args.BCELoss_ratio * bce + self.args.DiceLoss_ratio * dice
        if self.cli_weight > 0:
            p_c, t_c = prob, y_true.float()
            s = self.cli_downsample
            if s > 1:
                p_c = torch.nn.functional.max_pool2d(p_c, s)
                t_c = torch.nn.functional.max_pool2d(t_c, s)
            loss = loss + self.cli_weight * cl_dice_loss(p_c, t_c, self.cli_iters)
        return loss

# def build(args):
#     device = torch.device(args.device)
#     args.device = torch.device(args.device)

#     backbone = SAVSS(arch='Crack',
#                      out_indices=(0, 1, 2, 3),
#                      drop_path_rate=0.2,
#                      final_norm=True,
#                      convert_syncbn=True)
#     model = Decoder(backbone, args)
#     criterion = bce_dice(args)
#     criterion.to(device)

#     return model, criterion

# ========== 模型包装器类 ==========
class ModelWrapper(nn.Module):
    """统一包装不同模型的输出格式"""
    def __init__(self, base_model, output_index=-1):
        """
        Args:
            base_model: 基础模型
            output_index: 如果模型返回多个输出，指定使用哪个索引的输出（-1表示最后一个）
        """
        super().__init__()
        self.base_model = base_model
        self.output_index = output_index
    
    def forward(self, x):
        output = self.base_model(x)
        # 如果返回多个输出，取指定索引的输出
        if isinstance(output, (tuple, list)):
            return output[self.output_index]
        return output




def build(args):
    device = torch.device(args.device)
    args.device = torch.device(args.device)
    
    model_name = args.model_name.upper() if hasattr(args, 'model_name') else 'SCSEGAMBA'
    
    # 根据模型名称选择不同的模型
    if model_name == 'SCSEGAMBA':
        # 原始SCSegamba模型
        backbone = SAVSS(arch='Crack',
                         use_snakeconv=getattr(args, 'use_snakeconv', False),
                         snakeconv_stages=getattr(args, 'snakeconv_stages', 2),
                         use_pen=getattr(args, 'use_pen', False),
                         out_indices=(0, 1, 2, 3),
                         drop_path_rate=0.2,
                         final_norm=True,
                         convert_syncbn=True)
        model = Decoder(backbone, args)
        
    elif model_name == 'DEEPCRACK':
        # DeepCrack: 返回6个输出，最后一个fused是最终输出
        base_model = define_deepcrack(
            in_nc=3,
            num_classes=1,
            ngf=64,
            norm='batch',
            init_type='xavier',
            init_gain=0.02,
            gpu_ids=[]
        )
        model = ModelWrapper(base_model, output_index=-1)  # 使用最后一个输出fused
        
    elif model_name == 'UNET':
        # UNet: 直接返回单个输出
        base_model = define_unet(
            in_channels=3,
            num_classes=1,
            norm='batch',
            init_type='xavier',
            init_gain=0.02,
            gpu_ids=[]
        )
        model = base_model  # 不需要包装，直接使用
        
    elif model_name == 'CRACKFORMER':
        # CrackFormer: 返回6个输出，最后一个output是最终输出
        base_model = define_crackformer(
            norm='instance',
            init_type='normal',
            init_gain=0.002,
            gpu_ids=[]
        )
        model = ModelWrapper(base_model, output_index=-1)  # 使用最后一个输出
        
    elif model_name == 'DTRCNET' or model_name == 'CTCNET':
        # DTrCNet/CTCNet: 返回2个输出，第一个out_0是logits
        base_model = CTCNet()
        model = ModelWrapper(base_model, output_index=0)  # 使用第一个输出logits
        
    elif model_name == 'SIMCRACK':
        # SimCrack (SegPMIUNet): 返回2个输出，第一个是分割输出
        base_model = SegPMIUNet(n_channels=3, n_classes=1)
        model = ModelWrapper(base_model, output_index=0)  # 使用第一个输出
        
    elif model_name == 'FPHBN':
        # FPHBN: 返回6个输出，最后一个fused是最终输出
        base_model = define_fphbn(
            in_nc=3,
            num_classes=1,
            ngf=64,
            norm='batch',
            init_type='xavier',
            init_gain=0.02,
            gpu_ids=[]
        )
        model = ModelWrapper(base_model, output_index=-1)  # 使用最后一个输出fused
        
    elif model_name == 'CTCRACKSEG' or model_name == 'TRANSMUNET':
        # CTCrackSeg/TransMUNet: 返回单个输出（训练时可能返回2个）
        base_model = TransMUNet(n_classes=1)  # 去掉 n_channels 参数

        class TransMUNetWrapper(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
            def forward(self, x):
                out = self.base(x, istrain=False)  # 测试模式只返回一个输出
                return out
        model = TransMUNetWrapper(base_model)
        
    # 在 decoder.py 的 MAMBAIR 部分
    elif model_name == 'MAMBAIR':
        base_model = define_mambair(
            in_channels=3,
            num_classes=1,
            img_size=args.load_width,  # 使用args中的图像尺寸
            embed_dim=256,
            depths=(4, 4, 4, 4),
            num_heads=(3, 3, 3, 3),
            window_size=8,
            init_type='normal',
            init_gain=0.02,
            gpu_ids=[],
            patch_size=8  # 
        )
        model = base_model  # 直接使用，输出已经是[B,1,H,W]

    elif model_name == 'MAMBAIRV2' or model_name == 'MAMBAIR_V2':
        # MambaIRv2 分割模型（改进版：1次扫描）
        base_model = define_mambairv2(
            in_channels=3,
            num_classes=1,
            img_size=args.load_width,
            embed_dim=256,  
            depths=(4, 4, 4, 4),
            num_heads=(3, 3, 3, 3),
            window_size=8,
            init_type='normal',
            init_gain=0.02,
            gpu_ids=[],
            patch_size=8
        )
        model = base_model
    
    elif model_name == 'CSMAMBA' or model_name == 'CSMAMBA':
        # CSmamba: 基于Mamba的裂缝分割模型
        base_model = define_csmamba(
            in_channels=3,
            num_classes=1,
            img_size=args.load_width,  # 使用args中的图像尺寸
            d_state=16,
            drop_path_rate=0.1,
            init_type='normal',
            init_gain=0.02,
            gpu_ids=[]
        )
        model = base_model  # 已经通过wrapper处理了输出格式
        
    else:
        raise ValueError(f"Unsupported model_name: {model_name}. "
                       f"Supported models: SCSEGAMBA, DEEPCRACK, UNET, CRACKFORMER, "
                       f"DTRCNET, SIMCRACK, FPHBN, CTCRACKSEG, MAMBAIR, MAMBAIRV2, CSMAMBA")
    # 统一使用bce_dice损失函数
    criterion = bce_dice(args)
    
    # 移动到指定设备
    model.to(device)
    criterion.to(device)
    
    return model, criterion