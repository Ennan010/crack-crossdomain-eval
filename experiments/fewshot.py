"""标签效率实验：用目标域 x% 的标注做微调

回答一个很实际的问题：跨域崩塌后，到底需要重新标多少张图才能恢复？

做法（纯监督，不会像自训练那样塌）：
  1. 从目标域训练集中按比例抽样 N%
  2. 用这部分**真实标签**微调源模型
  3. 在目标域测试集上评估

用法:
  python experiments/fewshot.py --ckpt <权重> --target Crack500_O --ratio 0.1 --epochs 5
"""

import argparse
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")

from models.decoder import build                  # noqa: E402
from experiments.fast_metrics import fast_eval    # noqa: E402


def load_pair(img_path, lab_path, size=512):
    im = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None, None
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_CUBIC)
    t = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
    t = ((t - 0.5) / 0.5).unsqueeze(0)

    lab = cv2.imread(lab_path, cv2.IMREAD_GRAYSCALE)
    if lab is None:
        return None, None
    lab = cv2.resize(lab, (size, size), interpolation=cv2.INTER_NEAREST)
    m = torch.from_numpy((lab > 127).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return t, m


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
    net.load_state_dict(torch.load(ckpt, map_location="cuda")["model"], strict=False)
    return net


@torch.no_grad()
def evaluate(net, target, out_dir):
    net.eval()
    os.makedirs(out_dir, exist_ok=True)
    ti, tl = f"./data/{target}/test_img", f"./data/{target}/test_lab"
    for fn in sorted(os.listdir(ti)):
        stem = os.path.splitext(fn)[0]
        img, lab = load_pair(os.path.join(ti, fn), os.path.join(tl, stem + ".png"))
        if img is None:
            continue
        prob = torch.sigmoid(net(img.cuda()))[0, 0].cpu().numpy()
        np.save(os.path.join(out_dir, f"{stem}_pre.npy"), prob.astype(np.float32))
        cv2.imwrite(os.path.join(out_dir, f"{stem}_lab.png"), (lab[0, 0].numpy() * 255).astype(np.uint8))
    return fast_eval(out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--target", default="Crack500_O")
    ap.add_argument("--ratio", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    net = build_model(args.ckpt)
    tag = os.path.basename(os.path.dirname(args.ckpt))

    print(f"[ratio={args.ratio}] 适应前评估...")
    m0 = evaluate(net, args.target, f"./results/_fs/{tag}__{args.target}__r{args.ratio}__before")
    print(f"  before: mIoU={m0['mIoU']:.4f} F1={m0['F1']:.4f}")

    ti, tl = f"./data/{args.target}/train_img", f"./data/{args.target}/train_lab"
    files = sorted(os.listdir(ti))
    rng = np.random.RandomState(args.seed)
    k = max(1, int(len(files) * args.ratio))
    pick = rng.permutation(len(files))[:k]
    sel = [files[i] for i in pick]
    print(f"  使用 {k}/{len(files)} 张有标注图像")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    for ep in range(args.epochs):
        order = rng.permutation(len(sel))
        tot, cnt = 0.0, 0
        for i in order:
            stem = os.path.splitext(sel[i])[0]
            img, lab = load_pair(os.path.join(ti, sel[i]), os.path.join(tl, stem + ".png"))
            if img is None:
                continue
            img, lab = img.cuda(), lab.cuda()
            net.train()
            opt.zero_grad(set_to_none=True)
            logit = net(img)
            bce = F.binary_cross_entropy_with_logits(
                logit, lab, pos_weight=torch.tensor([10.0], device=logit.device))
            prob = logit.sigmoid()
            tp = (prob * lab).sum()
            den = prob.sum() + lab.sum()
            dice = 1 - (2 * tp + 1) / (den + 1)
            loss = 0.8333 * bce + 0.1667 * dice
            loss.backward()
            opt.step()
            tot += loss.item()
            cnt += 1
        print(f"  epoch{ep} loss={tot/max(cnt,1):.4f}")

    m = evaluate(net, args.target, f"./results/_fs/{tag}__{args.target}__r{args.ratio}")
    print(f"  after: mIoU={m['mIoU']:.4f} F1={m['F1']:.4f}  "
          f"(before F1={m0['F1']:.4f})")


if __name__ == "__main__":
    main()
