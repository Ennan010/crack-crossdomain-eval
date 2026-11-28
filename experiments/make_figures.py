"""Generate paper figures (except the architecture diagram).

Outputs to figures/paper/:
  figS1_qualitative.png   per-config prediction comparison
  fig2_acc_params.png    accuracy vs parameters
  fig3_threshold.png     F1 vs threshold
  fig4_breakage.png      connected-component visualisation
  fig5_crossdomain.png   in-domain vs cross-domain

Usage: python experiments/make_figures.py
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
from experiments.fast_metrics import fast_eval  # noqa: F401
from experiments.breakage_eval import count_components  # noqa: E402

OUT = "./figures/paper"
os.makedirs(OUT, exist_ok=True)

RUNS = {
    "Baseline": "results/2026_11_20_07:51:04_Model:SCSEGAMBA_->DeepCrack_O/test_final",
    "SnakeConv": "results/2026_11_20_08:03:06_Model:SCSEGAMBA_->DeepCrack_O/test_final",
    "PEN": "results/2026_11_21_05:43:11_Model:SCSEGAMBA_->DeepCrack_O/test_final",
    "Edge": "results/2026_11_21_07:13:04_Model:SCSEGAMBA_p30291_->DeepCrack_O/test_final",
}
PARAMS = {"Baseline": 3.0514, "SnakeConv": 3.1309, "PEN": 2.9946, "Edge": 3.0561,
          "BAW": 3.0514, "clDice": 3.0514, "KAN": 3.0514, "SnakeConv+clDice": 3.1309}
F1_TABLE = {
    "Baseline": 0.9139, "SnakeConv": 0.9177, "Edge": 0.9147, "BAW": 0.9133,
    "clDice": 0.9106, "PEN": 0.9054, "KAN": 0.8410, "SnakeConv+clDice": 0.8820,
}
DPI = 300


def per_image_br(d):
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
        n_gt, _, _ = count_components(gt)
        n_pr, _, _ = count_components((pr > 0.4).astype(np.uint8))
        if n_gt:
            out[stem] = (n_pr - n_gt) / n_gt
    return out


def fig_qualitative():
    br = {k: per_image_br(v) for k, v in RUNS.items() if os.path.isdir(v)}
    common = set.intersection(*[set(v) for v in br.values()])
    scored = sorted(common, key=lambda s: (br["SnakeConv"][s] - br["Baseline"][s]))[:3]

    cols = ["Input", "GT"] + list(RUNS.keys())
    fig, axes = plt.subplots(3, len(cols), figsize=(2.1 * len(cols), 6.6))
    for r, stem in enumerate(scored):
        img = cv2.imread(os.path.join("./data/DeepCrack_O/test_img", stem + ".jpg"))
        img = cv2.cvtColor(cv2.resize(img, (512, 512)), cv2.COLOR_BGR2RGB)
        axes[r, 0].imshow(img)
        gt = cv2.imread(os.path.join("./data/DeepCrack_O/test_lab", stem + ".png"), 0)
        axes[r, 1].imshow(gt, cmap="gray")
        for c, name in enumerate(RUNS.keys(), start=2):
            pred = np.load(os.path.join(RUNS[name], stem + "_pre.npy"))
            axes[r, c].imshow((pred > 0.4), cmap="gray")
        for c in range(len(cols)):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=10)
    plt.tight_layout()
    p = os.path.join(OUT, "figS1_qualitative.png")
    plt.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close()
    print("saved", p)


def fig_acc_params():
    """Horizontal bars + baseline noise band (clearer than a scatter)."""
    order = ["Baseline", "Edge", "SnakeConv", "BAW", "clDice", "PEN", "SnakeConv+clDice", "KAN"]
    ys = [F1_TABLE[n] for n in order]
    ps = [PARAMS.get(n, 3.0514) for n in order]

    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    ypos = np.arange(len(order))[::-1]
    ax.axvspan(0.9139, 0.9224, color="gray", alpha=0.25,
               label="Baseline run-to-run range")
    colors = ["tab:blue" if "SnakeConv" not in n else "tab:orange" for n in order]
    ax.barh(ypos, ys, color=colors, height=0.62)
    for y, v in zip(ypos, ys):
        ax.text(v + 0.0015, y, "%.4f" % v, va="center", ha="left",
                fontsize=8.5, color="0.15", weight="bold")
    ax.set_yticks(ypos)
    ax.set_yticklabels(["%s (%.2fM)" % (n, prm) for n, prm in zip(order, ps)], fontsize=9)
    ax.set_xlim(0.83, 0.95)
    ax.set_xlabel("F1 @ threshold 0.4")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    p2 = os.path.join(OUT, "fig2_acc_params.png")
    plt.savefig(p2, dpi=DPI)
    plt.close()
    print("saved", p2)


def fig_threshold():
    prf = os.path.join(RUNS["Baseline"], "test_final.prf")
    if not os.path.exists(prf):
        print("skip fig3, missing", prf)
        return
    d = np.loadtxt(prf)
    th, f1 = d[:, 0], d[:, 3]

    plt.figure(figsize=(5.0, 3.4))
    plt.plot(th, f1, lw=2)
    j = int(np.argmin(np.abs(th - 0.4)))
    k = int(np.argmax(f1))
    plt.axvline(0.4, color="tab:red", ls="--", lw=1)
    plt.scatter([th[j], th[k]], [f1[j], f1[k]], color="tab:red", zorder=3)
    plt.annotate("0.40: %.4f" % f1[j], (th[j], f1[j]), textcoords="offset points",
                 xytext=(8, -14), fontsize=8, color="tab:red")
    plt.annotate("best %.2f: %.4f" % (th[k], f1[k]), (th[k], f1[k]),
                 textcoords="offset points", xytext=(-70, 8),
                 fontsize=8, color="tab:red")
    plt.xlabel("Threshold")
    plt.ylabel("F1")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(OUT, "fig3_threshold.png")
    plt.savefig(p, dpi=DPI)
    plt.close()
    print("saved", p)


def fig_breakage():
    br = {k: per_image_br(v) for k, v in RUNS.items() if os.path.isdir(v)}
    common = set.intersection(*[set(v) for v in br.values()])
    stem = sorted(common, key=lambda s: (br["SnakeConv"][s] - br["Baseline"][s]))[0]

    def colorize(path):
        pred = np.load(os.path.join(path, stem + "_pre.npy"))
        b = (pred > 0.4).astype(np.uint8)
        cnt, labels, stats = count_components(b)   # 统一用面积>=30过滤
        vis = np.zeros_like(labels)
        rng = np.random.RandomState(1)
        k = 0
        for j in range(1, labels.max() + 1):
            if stats[j, cv2.CC_STAT_AREA] >= 30:
                k += 1
                vis[labels == j] = k
        colors = (rng.rand(k + 2, 3) * 255).astype(np.uint8)
        colors[0] = 0
        return cnt, colors[vis]

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    gt = cv2.imread(os.path.join("./data/DeepCrack_O/test_lab", stem + ".png"), 0)
    gtn = count_components((gt > 127).astype(np.uint8))[0]
    axes[0].imshow(gt, cmap="gray")
    axes[0].set_title("GT (%d comps)" % gtn, fontsize=9)

    for ax, name in zip(axes[1:3], ["Baseline", "SnakeConv"]):
        ncomp, vis = colorize(RUNS[name])
        ax.imshow(vis)
        ax.set_title("%s (%d comps)" % (name, ncomp), fontsize=9)

    ncomp, vis = colorize(RUNS["Edge"])
    axes[3].imshow(vis)
    axes[3].set_title("Edge (%d comps)" % ncomp, fontsize=9)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    p = os.path.join(OUT, "fig4_breakage.png")
    plt.savefig(p, dpi=DPI)
    plt.close()
    print("saved", p)


def fig_crossdomain():
    labels = ["DeepCrack\n(in-domain)", "DeepCrack->\nCrackMap", "DeepCrack->\nCrack500"]
    f1 = [0.9139, 0.6432, 0.5017]

    plt.figure(figsize=(4.6, 3.4))
    bars = plt.bar(labels, f1, color=["tab:green", "tab:orange", "tab:red"])
    for b, v in zip(bars, f1):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, "%.3f" % v,
                 ha="center", fontsize=9)
    plt.ylim(0, 1.05)
    plt.ylabel("F1 @ 0.4")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p = os.path.join(OUT, "fig5_crossdomain.png")
    plt.savefig(p, dpi=DPI)
    plt.close()
    print("saved", p)


if __name__ == "__main__":
    fig_acc_params()
    fig_threshold()
    if all(os.path.isdir(v) for v in RUNS.values()):
        fig_qualitative()
        fig_breakage()
    else:
        print("skip qualitative figures, some dirs missing")
    fig_crossdomain()
    print("done ->", OUT)
