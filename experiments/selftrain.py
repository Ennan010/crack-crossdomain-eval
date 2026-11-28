"""跨域自训练（self-training）基线 —— 稳定版

与朴素版的区别（朴素版实测会塌）：
  1. **冻结主干，只训练分割头**：源域特征本身迁移性不差，崩的是输出层；全参数微调反而破坏特征
  2. 正类加权（pos_weight）：裂缝占比 1-2%，不加权会塌向全背景
  3. 低置信区域直接忽略（权重=0），而不是按置信度软加权
  4. 水平翻转增强，抑制伪标签过拟合

用法:
  python experiments/selftrain.py --ckpt <权重> --target Crack500_O \
      --rounds 2 --epochs 3 --lr 1e-4 --freeze
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")

from models.decoder import build            # noqa: E402
from experiments.fast_metrics import fast_eval   # noqa: E402
from util.logger import get_logger          # noqa: E402


def load_img(path, size=512):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_CUBIC)
    t = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
    return ((t - 0.5) / 0.5).unsqueeze(0)


def build_model(ckpt):
    a = type("A", (), {})()
    a.device, a.model_name = "cuda", "SCSEGAMBA"
    a.load_width = a.load_height = 512
    a.BCELoss_ratio, a.DiceLoss_ratio = 0.8333, 0.1667
    a.dataset_mode, a.use_snakeconv, a.snakeconv_stages = "crack", False, 2
    a.cli_weight, a.cli_iters, a.cli_downsample = 0.0, 8, 4
    a.baw_weight, a.baw_beta, a.baw_gamma = 0.0, 0.5, 0.5
    net, _ = build(a)
    net.cuda()
    sd = torch.load(ckpt, map_location="cuda")["model"]
    net.load_state_dict(sd, strict=False)
    return net


@torch.no_grad()
def teacher_prob(net, img):
    net.eval()
    return torch.sigmoid(net(img))


def train_round(net, imgs, args, round_idx):
    params = [p for n, p in net.named_parameters()
              if (not args.freeze) or n.startswith("MFS")]
    print(f"  可训练参数: {sum(p.numel() for p in params)/1e6:.3f}M / "
          f"{sum(p.numel() for p in net.parameters())/1e6:.3f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    n = len(imgs)

    for ep in range(args.epochs):
        order = np.random.RandomState(round_idx * 1000 + ep).permutation(n)
        tot, cnt = 0.0, 0
        for k, i in enumerate(order):
            img = load_img(imgs[i])
            if img is None:
                continue
            img = img.cuda()

            prob_t = teacher_prob(net, img)
            pseudo = (prob_t > 0.5).float()
            conf = (prob_t - 0.5).abs() * 2.0
            weight = (conf > 0.5).float() * conf      # 低置信直接忽略

            if args.flip and np.random.rand() < 0.5:
                img = torch.flip(img, dims=[3])
                pseudo = torch.flip(pseudo, dims=[3])
                weight = torch.flip(weight, dims=[3])

            if weight.sum() < 1e-3:
                continue

            net.train()
            opt.zero_grad(set_to_none=True)
            logit = net(img)
            bce = F.binary_cross_entropy_with_logits(
                logit, pseudo, reduction="none",
                pos_weight=torch.tensor([args.pos_weight], device=logit.device))
            bce = (bce * weight).sum() / (weight.sum() + 1e-6)

            prob = logit.sigmoid()
            tp = (prob * pseudo * weight).sum()
            den = (prob * weight).sum() + (pseudo * weight).sum()
            dice = 1 - (2 * tp + 1) / (den + 1)
            loss = 0.8333 * bce + 0.1667 * dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            tot += loss.item()
            cnt += 1
            if (k + 1) % 200 == 0:
                print(f"    r{round_idx} ep{ep} {k+1}/{n} loss={tot/cnt:.4f}")
        print(f"  round{round_idx} epoch{ep} done, loss={tot/max(cnt,1):.4f}")


@torch.no_grad()
def evaluate_on_target(net, target, out_dir):
    net.eval()
    tgt_img = f"./data/{target}/test_img"
    tgt_lab = f"./data/{target}/test_lab"
    os.makedirs(out_dir, exist_ok=True)
    for fn in sorted(os.listdir(tgt_img)):
        img = load_img(os.path.join(tgt_img, fn))
        if img is None:
            continue
        prob = torch.sigmoid(net(img.cuda()))[0, 0].cpu().numpy()
        stem = os.path.splitext(fn)[0]
        np.save(os.path.join(out_dir, f"{stem}_pre.npy"), prob.astype(np.float32))
        lab = cv2.imread(os.path.join(tgt_lab, stem + ".png"), cv2.IMREAD_GRAYSCALE)
        if lab is None:
            continue
        if lab.shape[:2] != (512, 512):
            lab = cv2.resize(lab, (512, 512), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(out_dir, f"{stem}_lab.png"), lab)

    return fast_eval(out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--target", default="Crack500_O")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--freeze", action="store_true", help="只训练分割头")
    ap.add_argument("--flip", action="store_true", default=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="st")
    args = ap.parse_args()

    src_run = os.path.basename(os.path.dirname(args.ckpt))
    net = build_model(args.ckpt)

    print("=== 适应前 ===")
    m0 = evaluate_on_target(net, args.target, f"./results/_st/{src_run}__{args.target}__before")
    print(f"  before: mIoU={m0['mIoU']:.4f} F1={m0['F1']:.4f}")

    d = f"./data/{args.target}/train_img"
    imgs = [os.path.join(d, f) for f in sorted(os.listdir(d))]
    if args.limit:
        imgs = imgs[:args.limit]
    print(f"目标域无标注图像: {len(imgs)} 张")

    best = m0
    for r in range(args.rounds):
        print(f"\n=== round {r+1}/{args.rounds} ===")
        t0 = time.time()
        train_round(net, imgs, args, r)
        print(f"  用时 {(time.time()-t0)/60:.1f} 分钟")
        m = evaluate_on_target(net, args.target, f"./results/_st/{src_run}__{args.target}__r{r+1}")
        print(f"  after r{r+1}: mIoU={m['mIoU']:.4f} F1={m['F1']:.4f}")
        best = m

    print(f"\n最终: mIoU={best['mIoU']:.4f} F1={best['F1']:.4f}  (before F1={m0['F1']:.4f})")


if __name__ == "__main__":
    main()
