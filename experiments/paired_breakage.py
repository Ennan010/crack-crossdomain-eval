"""逐图断裂率配对分析

目的：run 级别的均值受单次训练波动影响大（两个同配置基线 BR 差 0.1）。
      改成"同一张测试图上比较"，可以控制图片难度这个最大的方差来源，
      配对差值比两组均值敏感得多。

用法: python experiments/paired_breakage.py
"""

import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from experiments.breakage_eval import count_components, MIN_AREA  # noqa: E402

THRESH = 0.4


def per_image_br(results_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*_pre.npy"))):
        stem = os.path.basename(f).rsplit("_pre", 1)[0]
        lab = os.path.join(results_dir, stem + "_lab.png")
        if not os.path.exists(lab):
            continue
        gt = cv2.imread(lab, cv2.IMREAD_GRAYSCALE)
        gt = (gt > 127).astype(np.uint8)
        pr = np.load(f)
        if pr.shape != gt.shape:
            pr = cv2.resize(pr, (gt.shape[1], gt.shape[0]))
        pr_bin = (pr > THRESH).astype(np.uint8)
        n_gt, _, _ = count_components(gt)
        if n_gt == 0:
            continue
        n_pr, _, _ = count_components(pr_bin)
        out[stem] = (n_pr - n_gt) / n_gt
    return out


def main():
    runs = {}
    for d in sorted(glob.glob("./results/*/test_final")):
        name = d.split("/")[-2]
        if "_cross" in d or "_fda" in d:
            continue
        if "CrackMap" in name:
            continue
        runs[name] = per_image_br(d)

    base1 = "2026_11_20_07:51:04_Model:SCSEGAMBA_->DeepCrack_O"
    base2 = "2026_11_20_07:51:44_Model:SCSEGAMBA_->DeepCrack_O"
    sgbc = "2026_11_20_08:03:06_Model:SCSEGAMBA_->DeepCrack_O"
    cli = "2026_11_20_10:45:11_Model:SCSEGAMBA_->DeepCrack_O"
    both = "2026_11_20_11:53:02_Model:SCSEGAMBA_->DeepCrack_O"

    print(f"{'run':<16} {'mean BR':>9} {'median':>9} {'std':>8}")
    print("-" * 46)
    for tag, key in (("baseline#1", base1), ("baseline#2", base2), ("SnakeConv", sgbc),
                     ("clDice", cli), ("SnakeConv+clDice", both)):
        if key not in runs:
            print(f"{tag:<16} 缺失")
            continue
        v = np.array(list(runs[key].values()))
        print(f"{tag:<16} {v.mean():>9.3f} {np.median(v):>9.3f} {v.std():>8.3f}")

    def paired(a_key, b_key, la, lb):
        a, b = runs[a_key], runs[b_key]
        common = sorted(set(a) & set(b))
        if not common:
            print(f"\n{la} vs {lb}: 无公共图")
            return
        d = np.array([a[k] - b[k] for k in common])
        se = d.std(ddof=1) / np.sqrt(len(d))
        t = d.mean() / se if se > 0 else 0.0
        print(f"\n{la} vs {lb}（配对，n={len(d)}）")
        print(f"  平均差 = {d.mean():+.3f}   SE = {se:.3f}   t = {t:+.2f}")
        print(f"  95% CI = [{d.mean()-1.96*se:+.3f}, {d.mean()+1.96*se:+.3f}]")
        print(f"  改善比例 = {(d < 0).mean()*100:.1f}% 的图断裂更少")

    paired(sgbc, base1, "SnakeConv", "baseline#1")
    paired(sgbc, base2, "SnakeConv", "baseline#2")
    paired(base2, base1, "baseline#2", "baseline#1（噪声参照）")


if __name__ == "__main__":
    main()
