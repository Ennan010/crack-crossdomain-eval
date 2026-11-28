"""用基线 #1 重跑 FDA，得到与表 5 一致的 before/after（阈值 0.4）。"""
import os
import sys
import cv2
import numpy as np
import torch

sys.path.insert(0, ".")
from models.decoder import build
from datasets.crack_dataset import CrackDataset
from experiments.fast_metrics import fast_eval

CKPT = "checkpoints/weights/2026_11_20_07:51:04_Model:SCSEGAMBA_->DeepCrack_O/checkpoint_best.pth"
TARGET = "Crack500_O"
SOURCE = "DeepCrack_O"


def build_model():
    a = type("A", (), {})()
    a.device, a.model_name = "cuda", "SCSEGAMBA"
    a.load_width = a.load_height = 512
    a.BCELoss_ratio, a.DiceLoss_ratio = 0.8333, 0.1667
    a.dataset_mode, a.use_snakeconv, a.snakeconv_stages = "crack", False, 2
    a.cli_weight, a.cli_iters, a.cli_downsample = 0.0, 8, 4
    a.baw_weight, a.baw_beta, a.baw_gamma = 0.0, 0.5, 0.5
    a.edge_aux = a.kan_head = a.use_pen = False
    net, _ = build(a)
    net.cuda().eval()
    net.load_state_dict(torch.load(CKPT, map_location="cuda")["model"], strict=False)
    return net


def load_src(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_CUBIC)
    t = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
    return ((t - 0.5) / 0.5).unsqueeze(0).cuda()


def fda(source, target, beta=0.01):
    h, w = target.shape[-2:]
    fs = torch.fft.fftshift(torch.fft.fft2(source))
    ft = torch.fft.fftshift(torch.fft.fft2(target))
    amp_s, pha_t = torch.abs(fs), torch.angle(ft)
    amp_t = torch.abs(ft)
    b = int(min(h, w) * beta)
    cy, cx = h // 2, w // 2
    amp_t[:, :, cy - b:cy + b, cx - b:cx + b] = amp_s[:, :, cy - b:cy + b, cx - b:cx + b]
    out = torch.real(torch.fft.ifftshift(torch.fft.ifft2(amp_t * torch.exp(1j * pha_t))))
    return out.clamp(-1, 1)


net = build_model()
da = type("A", (), {})()
da.dataset_path = f"./data/{TARGET}"
da.phase = "test"
da.load_width = da.load_height = 512
ds = CrackDataset(da)

src_files = sorted(os.listdir(f"./data/{SOURCE}/train_img"))
rng = np.random.RandomState(0)

for mode in ("before", "after"):
    out = f"./results/_fda_re/{mode}"
    os.makedirs(out, exist_ok=True)
    with torch.no_grad():
        for i in range(len(ds)):
            data = ds[i]
            img = data["image"].unsqueeze(0).cuda()
            if mode == "after":
                sf = src_files[rng.randint(len(src_files))]
                img = fda(load_src(os.path.join(f"./data/{SOURCE}/train_img", sf)), img, 0.01)
            pred = torch.sigmoid(net(img))[0, 0].cpu().numpy()
            lab = data["label"][0].cpu().numpy()
            stem = os.path.basename(data["A_paths"]).split(".")[0]
            np.save(os.path.join(out, f"{stem}_pre.npy"), pred.astype(np.float32))
            cv2.imwrite(os.path.join(out, f"{stem}_lab.png"), (lab * 255).astype(np.uint8))
    m = fast_eval(out)
    print(f"{mode}: mIoU={m['mIoU']:.4f}  F1={m['F1']:.4f}", flush=True)
