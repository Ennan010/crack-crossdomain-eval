"""Compute the full 3x3 cross-domain matrix.

Uses the official CrackDataset loader so that image/label preprocessing is
identical to training. For each (source model, target dataset) pair, run
inference on the target test set and evaluate at a fixed threshold.

Usage:
  python experiments/cross_matrix.py --dc <pth> --cm <pth> --c5 <pth>
"""

import argparse
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, ".")

from models.decoder import build                  # noqa: E402
from datasets.crack_dataset import CrackDataset   # noqa: E402
from experiments.fast_metrics import fast_eval    # noqa: E402

DATASETS = ["DeepCrack_O", "CrackMap_O", "Crack500_O"]


def build_model(ckpt):
    a = SimpleNamespace(
        device="cuda", model_name="SCSEGAMBA", load_width=512, load_height=512,
        BCELoss_ratio=0.8333, DiceLoss_ratio=0.1667, dataset_mode="crack",
        use_snakeconv=False, snakeconv_stages=2, cli_weight=0.0, cli_iters=8,
        cli_downsample=4, baw_weight=0.0, baw_beta=0.5, baw_gamma=0.5,
        edge_aux=False, kan_head=False, use_pen=False,
    )
    net, _ = build(a)
    net.cuda()
    net.load_state_dict(torch.load(ckpt, map_location="cuda")["model"], strict=False)
    net.eval()
    return net


@torch.no_grad()
def infer(net, target, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    args = SimpleNamespace(dataset_path=f"./data/{target}", phase="test",
                           load_width=512, load_height=512)
    ds = CrackDataset(args)
    for i in range(len(ds)):
        data = ds[i]
        x = data["image"].unsqueeze(0).cuda()
        lab = data["label"][0].cpu().numpy()          # 0/1, 512x512
        stem = os.path.basename(data["A_paths"]).split(".")[0]

        prob = torch.sigmoid(net(x))[0, 0].cpu().numpy()
        np.save(os.path.join(out_dir, f"{stem}_pre.npy"), prob.astype(np.float32))
        cv2.imwrite(os.path.join(out_dir, f"{stem}_lab.png"),
                    (lab * 255).astype(np.uint8))
    return fast_eval(out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dc", required=True)
    ap.add_argument("--cm", required=True)
    ap.add_argument("--c5", required=True)
    args = ap.parse_args()

    sources = [("DeepCrack", args.dc), ("CrackMap", args.cm), ("Crack500", args.c5)]

    print("source\\target : " + "  ".join("%-12s" % t for t in DATASETS))
    for sname, ckpt in sources:
        net = build_model(ckpt)
        row = []
        for t in DATASETS:
            out = f"./results/_matrix/{sname}__to__{t}"
            m = infer(net, t, out)
            row.append("%.4f/%.4f" % (m["mIoU"], m["F1"]))
        print("%-13s : %s" % (sname, "  ".join(row)), flush=True)
        del net
        torch.cuda.empty_cache()

    print("\n(cell = mIoU/F1 @ threshold 0.4)")


if __name__ == "__main__":
    main()
