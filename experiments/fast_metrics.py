"""向量化评估（比原 eval/evaluate.py 快两个数量级）

原实现对每个阈值、每张图做一次全尺寸 numpy 比较，675 张图 × 101 阈值 × 4 个指标
要跑 20+ 分钟。这里改成整批矩阵运算，同样的图几秒钟。

指标口径与论文一致：
  mIoU / F1 / P / R   取固定阈值 0.4（主口径）
  ODS                 = 全局最优阈值下的最大 F1
  OIS                 = 每张图各自最优阈值下的 F1 平均
  mIoU_opt / F1_opt   取最优阈值的参考值

用法:
  from experiments.fast_metrics import fast_eval
  m = fast_eval("results/xxx/test_final")
"""

import glob
import os

import cv2
import numpy as np

THRESHOLDS = np.linspace(0, 1, 101)
FIXED = 0.4


def _load_dir(d):
    preds, gts = [], []
    for f in sorted(glob.glob(os.path.join(d, "*_pre.npy"))):
        stem = os.path.basename(f).rsplit("_pre", 1)[0]
        lab = os.path.join(d, stem + "_lab.png")
        if not os.path.exists(lab):
            continue
        gt = cv2.imread(lab, cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        gt = (gt > 127).astype(np.uint8)
        pr = np.load(f)
        if pr.shape != gt.shape:
            pr = cv2.resize(pr, (gt.shape[1], gt.shape[0]))
        preds.append(pr.astype(np.float32))
        gts.append(gt)
    if not preds:
        raise RuntimeError(f"{d} 里没有可用的预测/标签对")
    return np.stack(preds), np.stack(gts)


def fast_eval(results_dir, thresholds=THRESHOLDS, fixed=FIXED):
    pred, gt = _load_dir(results_dir)          # [N,H,W]
    n = pred.shape[0]
    gt_sum = gt.sum(axis=(1, 2)).astype(np.float64)

    # 逐阈值累计 TP/FP/FN（一次性对 padding 后的数组做比较）
    tp = np.zeros(len(thresholds))
    fp = np.zeros(len(thresholds))
    fn = np.zeros(len(thresholds))
    iou = np.zeros(len(thresholds))
    per_img_best = np.zeros(n)

    pred_flat = pred.reshape(n, -1)
    gt_bool = gt.reshape(n, -1).astype(bool)
    total = pred_flat.shape[1]

    for ti, t in enumerate(thresholds):
        pb = pred_flat > t                      # bool，不做 float 转换
        tp_i = (pb & gt_bool).sum(axis=1).astype(np.float64)
        pred_sum = pb.sum(axis=1).astype(np.float64)
        fp_i = pred_sum - tp_i
        fn_i = gt_sum - tp_i

        tp[ti] = tp_i.sum()
        fp[ti] = fp_i.sum()
        fn[ti] = fn_i.sum()

        union = pred_sum + gt_sum - tp_i
        fg_iou = np.where(union > 0, tp_i / np.maximum(union, 1e-9), 1.0)
        # (1-p)(1-g) = 1 - p - g + p*g，避免生成大数组
        bg_inter = total - pred_sum - gt_sum + tp_i
        bg_union = (total - pred_sum) + (total - gt_sum) - bg_inter
        bg_iou = np.where(bg_union > 0, bg_inter / np.maximum(bg_union, 1e-9), 1.0)
        iou[ti] = ((fg_iou + bg_iou) / 2).mean()

        p_i = np.where(tp_i + fp_i > 0, tp_i / np.maximum(tp_i + fp_i, 1e-9), 0.0)
        r_i = np.where(gt_sum > 0, tp_i / np.maximum(gt_sum, 1e-9), 0.0)
        f_i = np.where(p_i + r_i > 0, 2 * p_i * r_i / np.maximum(p_i + r_i, 1e-9), 0.0)
        per_img_best = np.maximum(per_img_best, f_i)

    P = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-9), 1.0)
    R = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1e-9), 0.0)
    F = np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-9), 0.0)

    j = int(np.argmin(np.abs(thresholds - fixed)))
    k = int(np.argmax(F))
    return {
        "n": int(n),
        "thresh": float(thresholds[j]),
        "mIoU": float(iou[j]),
        "F1": float(F[j]),
        "Precision": float(P[j]),
        "Recall": float(R[j]),
        "ODS": float(F[k]),
        "OIS": float(per_img_best.mean()),
        "mIoU_opt": float(iou.max()),
        "F1_opt": float(F.max()),
    }


if __name__ == "__main__":
    import sys
    import time

    for d in sys.argv[1:]:
        t0 = time.time()
        m = fast_eval(d)
        print(f"{d.split('/')[-2][:40]:<40} n={m['n']:<4} "
              f"mIoU={m['mIoU']:.4f} F1={m['F1']:.4f} ODS={m['ODS']:.4f} "
              f"OIS={m['OIS']:.4f}  ({time.time()-t0:.1f}s)")
