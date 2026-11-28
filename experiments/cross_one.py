"""Single-source cross-domain evaluation (for seed/variance checks).

Usage: python experiments/cross_one.py --ckpt <pth> --targets CrackMap_O Crack500_O DeepCrack_O
"""
import argparse
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, ".")
from models.decoder import build
from datasets.crack_dataset import CrackDataset
from experiments.fast_metrics import fast_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="seed2")
    ap.add_argument("--targets", nargs="+",
                    default=["DeepCrack_O", "CrackMap_O", "Crack500_O"])
    args = ap.parse_args()

    a = SimpleNamespace(device="cuda", model_name="SCSEGAMBA", load_width=512, load_height=512,
                        BCELoss_ratio=0.8333, DiceLoss_ratio=0.1667, dataset_mode="crack",
                        use_snakeconv=False, snakeconv_stages=2, cli_weight=0.0, cli_iters=8,
                        cli_downsample=4, baw_weight=0.0, baw_beta=0.5, baw_gamma=0.5,
                        edge_aux=False, kan_head=False, use_pen=False)
    net, _ = build(a)
    net.cuda()
    net.load_state_dict(torch.load(args.ckpt, map_location="cuda")["model"], strict=False)
    net.eval()

    for t in args.targets:
        da = SimpleNamespace(dataset_path=f"./data/{t}", phase="test",
                             load_width=512, load_height=512)
        ds = CrackDataset(da)
        out = f"./results/_{args.tag}/{t}"
        os.makedirs(out, exist_ok=True)
        with torch.no_grad():
            for i in range(len(ds)):
                data = ds[i]
                x = data["image"].unsqueeze(0).cuda()
                lab = data["label"][0].cpu().numpy()
                stem = os.path.basename(data["A_paths"]).split(".")[0]
                prob = torch.sigmoid(net(x))[0, 0].cpu().numpy()
                np.save(os.path.join(out, f"{stem}_pre.npy"), prob.astype(np.float32))
                cv2.imwrite(os.path.join(out, f"{stem}_lab.png"),
                            (lab * 255).astype(np.uint8))
        m = fast_eval(out)
        print(f"{t}: mIoU={m['mIoU']:.4f}  F1={m['F1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
