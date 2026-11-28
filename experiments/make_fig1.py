"""Figure 1: source-domain success vs target-domain failure.

Layout 3 rows x 3 cols: Input | GT | Prediction
  row 1: DeepCrack (source) - a good case
  row 2: CrackMap (target)  - a failing case
  row 3: Crack500 (target)  - a failing case

Usage: python experiments/make_fig1.py
"""

import glob
import os
import sys

import cv2
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")

OUT = "./figures/paper"
os.makedirs(OUT, exist_ok=True)

SRC_DIR = "results/2026_11_20_07:51:04_Model:SCSEGAMBA_->DeepCrack_O/test_final"
TGT = {
    "CrackMap": "results/_cross/2026_11_20_07:51:04_Model:SCSEGAMBA_->DeepCrack_O__to__CrackMap_O",
    "Crack500": "results/_cross/2026_11_20_07:51:04_Model:SCSEGAMBA_->DeepCrack_O__to__Crack500_O",
}
IMG_DIR = {
    "DeepCrack": "./data/DeepCrack_O/test_img",
    "CrackMap": "./data/CrackMap_O/test_img",
    "Crack500": "./data/Crack500_O/test_img",
}


def per_image_f1(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*_pre.npy"))):
        stem = os.path.basename(f).rsplit("_pre", 1)[0]
        lab = os.path.join(d, stem + "_lab.png")
        if not os.path.exists(lab):
            continue
        gt = cv2.imread(lab, cv2.IMREAD_GRAYSCALE)
        gt = (gt > 127).astype(np.uint8)
        pr = np.load(f)
        if pr.shape != gt.shape:
            pr = cv2.resize(pr, (gt.shape[1], gt.shape[0]))
        pb = (pr > 0.4).astype(np.uint8)
        tp = int(((pb == 1) & (gt == 1)).sum())
        fp = int(((pb == 1) & (gt == 0)).sum())
        fn = int(((pb == 0) & (gt == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[stem] = (2 * p * r / (p + r)) if p + r else 0.0
    return out


def load_img(ds, stem):
    for ext in (".jpg", ".png", ".JPG"):
        p = os.path.join(IMG_DIR[ds], stem + ext)
        if os.path.exists(p):
            im = cv2.imread(p)
            if im is not None:
                return cv2.cvtColor(cv2.resize(im, (512, 512)), cv2.COLOR_BGR2RGB)
    return np.zeros((512, 512, 3), np.uint8)


def gt_ratio(d, stem):
    lab = os.path.join(d, stem + "_lab.png")
    if not os.path.exists(lab):
        return 0.0
    g = cv2.imread(lab, cv2.IMREAD_GRAYSCALE)
    return float((g > 127).mean()) if g is not None else 0.0


def pick(d, mode):
    f1 = per_image_f1(d)
    if not f1:
        return None, 0.0
    # 只在 GT 有明显裂缝的图上挑，避免选中"无裂缝"图造成假失败
    cand = {k: v for k, v in f1.items() if 0.012 < gt_ratio(d, k) < 0.30}
    if not cand:
        cand = f1
    stem = (max if mode > 0 else min)(cand, key=cand.get)
    return stem, cand[stem]


def main():
    rows = []

    stem, f1 = pick(SRC_DIR, +1)
    rows.append(("DeepCrack (source)", stem, f1, SRC_DIR))

    for name, d in TGT.items():
        stem, f1 = pick(d, -1)
        rows.append((name + " (target)", stem, f1, d))

    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.8))
    for r, (title, stem, f1, d) in enumerate(rows):
        ds = title.split(" ")[0]
        img = load_img(ds, stem)
        gt = cv2.imread(os.path.join(d, stem + "_lab.png"), 0)
        pr = np.load(os.path.join(d, stem + "_pre.npy"))
        if pr.shape != gt.shape:
            pr = cv2.resize(pr, (gt.shape[1], gt.shape[0]))

        axes[r, 0].imshow(img)
        axes[r, 1].imshow(gt, cmap="gray")
        axes[r, 2].imshow(pr > 0.4, cmap="gray")
        axes[r, 0].set_ylabel("%s\nF1=%.3f" % (title, f1), fontsize=9)
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        if r == 0:
            for c, t in enumerate(["Input", "Ground truth", "Prediction"]):
                axes[r, c].set_title(t, fontsize=10)

    plt.tight_layout()
    p = os.path.join(OUT, "fig1_motivation.png")
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    print("saved", p)
    for title, stem, f1, d in rows:
        print("  %-22s %-30s F1=%.4f gt=%.3f" % (title, stem, f1, gt_ratio(d, stem)))


if __name__ == "__main__":
    main()
