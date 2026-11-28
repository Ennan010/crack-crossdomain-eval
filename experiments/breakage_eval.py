"""裂缝断裂率 / 碎片化评估

动机：mIoU 对"断开"极不敏感 —— 一条裂缝断成五截，mIoU 可能只掉 1 个点。
      但工程上断裂的裂缝等于没检测到。需要单独的连通性指标。

指标定义（都基于二值预测与 GT）：
  1. Break Rate (BR) = (N_pred - N_gt) / N_gt
     连通域数量相对 GT 的膨胀率。完全正确 = 0，断得越多越大。
  2. Fragmentation (Frag) = 每个 GT 连通域平均被切成几段。完全正确 = 1。
  3. Skeleton Coverage (SC) = 预测骨架覆盖了多少 GT 骨架。越高越完整。

用法: python experiments/breakage_eval.py
"""

import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")

MIN_AREA = 30          # 小于这个面积的连通域当作噪点忽略
THRESH = 0.4           # 固定阈值，与主指标一致


def skeleton(bin_img):
    """形态学骨架（不依赖 ximgproc）"""
    img = bin_img.copy()
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, elem)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = cv2.erode(img, elem)
        if cv2.countNonZero(img) == 0:
            break
    return skel


def count_components(bin_img, min_area=MIN_AREA):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img, connectivity=8)
    return sum(1 for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area), labels, stats


def evaluate_dir(d):
    pres = sorted(glob.glob(os.path.join(d, "*_pre.npy")))
    if not pres:
        pres = sorted(glob.glob(os.path.join(d, "*_pre.png")))

    brs, frags, scs = [], [], []
    for f in pres:
        stem = os.path.basename(f).rsplit("_pre", 1)[0]
        lab_path = os.path.join(d, stem + "_lab.png")
        if not os.path.exists(lab_path):
            continue
        gt = cv2.imread(lab_path, cv2.IMREAD_GRAYSCALE)
        gt = (gt > 127).astype(np.uint8)

        if f.endswith(".npy"):
            pr = np.load(f)
        else:
            pr = cv2.imread(f, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        if pr.shape != gt.shape:
            pr = cv2.resize(pr, (gt.shape[1], gt.shape[0]))
        pr_bin = (pr > THRESH).astype(np.uint8)

        n_gt, _, _ = count_components(gt)
        n_pr, labels_pr, _ = count_components(pr_bin)
        if n_gt == 0:
            continue

        brs.append((n_pr - n_gt) / n_gt)

        # 每个 GT 连通域被几个预测连通域覆盖
        n_gt_all, labels_gt, stats_gt, _ = cv2.connectedComponentsWithStats(gt, connectivity=8)
        frag = []
        for k in range(1, n_gt_all):
            if stats_gt[k, cv2.CC_STAT_AREA] < MIN_AREA:
                continue
            m = labels_gt == k
            preds = np.unique(labels_pr[m])
            preds = preds[preds > 0]
            frag.append(max(len(preds), 1))
        if frag:
            frags.append(float(np.mean(frag)))

        # 骨架覆盖率：GT 骨架里有多少被预测覆盖（膨胀 2px 容忍）
        sk_gt = skeleton(gt)
        if sk_gt.sum() > 0:
            pr_dil = cv2.dilate(pr_bin, np.ones((5, 5), np.uint8))
            scs.append(float((sk_gt & pr_dil).sum()) / float(sk_gt.sum()))

    return (np.mean(brs) if brs else float("nan"),
            np.mean(frags) if frags else float("nan"),
            np.mean(scs) if scs else float("nan"),
            len(brs))


def main():
    print(f"{'run':<44} {'BR↓':>7} {'Frag↓':>7} {'SC↑':>7} {'n':>5}")
    print("-" * 76)
    for d in sorted(glob.glob("./results/*/test_final")):
        name = d.split("/")[-2]
        if "_cross" in d or "_fda" in d:
            continue
        try:
            br, frag, sc, n = evaluate_dir(d)
            print(f"{name[:44]:<44} {br:>7.3f} {frag:>7.2f} {sc:>7.3f} {n:>5}")
        except Exception as e:
            print(f"{name[:44]:<44} 失败 {type(e).__name__}: {str(e)[:30]}")


if __name__ == "__main__":
    main()
