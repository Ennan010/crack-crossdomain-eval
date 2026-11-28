import numpy as np
import os
import logging
import glob
import cv2
from eval import data_io


def cal_global_acc(pred, gt):
    h, w = gt.shape
    return [np.sum(pred == gt), float(h * w)]


def get_statistics_seg(pred, gt, num_cls=2):
    h, w = gt.shape
    statistics = []
    for i in range(num_cls):
        tp = np.sum((pred == i) & (gt == i))
        fp = np.sum((pred == i) & (gt != i))
        fn = np.sum((pred != i) & (gt == i))
        statistics.append([tp, fp, fn])
    return statistics


def get_statistics_prf(pred, gt):
    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    return [tp, fp, fn]


def segment_metrics(pred_list, gt_list, num_cls=2):
    global_accuracy_cur = []
    statistics = []

    for pred, gt in zip(pred_list, gt_list):
        gt_img = (gt / 255).astype("uint8")
        pred_img = (pred / 255).astype("uint8")
        global_accuracy_cur.append(cal_global_acc(pred_img, gt_img))
        statistics.append(get_statistics_seg(pred_img, gt_img, num_cls))

    global_acc = np.sum([v[0] for v in global_accuracy_cur]) / np.sum(
        [v[1] for v in global_accuracy_cur]
    )
    counts = []
    for i in range(num_cls):
        tp = np.sum([v[i][0] for v in statistics])
        fp = np.sum([v[i][1] for v in statistics])
        fn = np.sum([v[i][2] for v in statistics])

        counts.append([tp, fp, fn])

    mean_acc = np.sum([v[0] / (v[0] + v[2]) for v in counts]) / num_cls
    mean_iou_acc = np.sum([v[0] / (np.sum(v)) for v in counts]) / num_cls

    return global_acc, mean_acc, mean_iou_acc


def prf_metrics(pred_list, gt_list):
    statistics = []

    for pred, gt in zip(pred_list, gt_list):
        gt_img = (gt / 255).astype("uint8")
        pred_img = (((pred / np.max(pred)) > 0.5)).astype("uint8")
        statistics.append(get_statistics_prf(pred_img, gt_img))

    tp = np.sum([v[0] for v in statistics])
    fp = np.sum([v[1] for v in statistics])
    fn = np.sum([v[2] for v in statistics])
    print("tp:{}, fp:{}, fn:{}".format(tp, fp, fn))
    p_acc = 1.0 if tp == 0 and fp == 0 else tp / (tp + fp)
    r_acc = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    f_acc = 0.0 if (p_acc + r_acc) == 0 else 2 * p_acc * r_acc / (p_acc + r_acc)
    return p_acc, r_acc, f_acc


# def cal_prf_metrics(pred_list, gt_list, thresh_step=0.01):
#     """
#     计算 PR 曲线：
#     - 先对每一张预测图做一次归一化，再在不同阈值上重复利用，避免在阈值循环里频繁 p.min()/p.max() 导致评估很慢
#     """
#     # 1) 预处理预测图：映射到 [0,1] 且做 min-max 归一化
#     norm_pred_list = []
#     for pred in pred_list:
#         p = pred.astype(np.float32)
#         # 若是 [-1,1]，先映射到 [0,1]
#         p_min, p_max = p.min(), p.max()
#         if p_min >= -1.0 and p_max <= 1.0 and p_min < 0.0:
#             p = (p + 1.0) / 2.0
#             p_min, p_max = p.min(), p.max()
#         # 对每张图做一次 min-max 归一化，拉满动态范围
#         if p_max > p_min:
#             p = (p - p_min) / (p_max - p_min)
#         else:
#             p = np.zeros_like(p, dtype=np.float32)
#         norm_pred_list.append(p)
def cal_prf_metrics(pred_list, gt_list, thresh_step=0.01):
    """
    计算 PR 曲线：
    - 如果预测值已经是[0,1]范围的概率值，直接使用
    - 如果是[-1,1]范围，映射到[0,1]
    - 如果值域不在[0,1]或[-1,1]，才做min-max归一化
    """
    norm_pred_list = []
    for pred in pred_list:
        p = pred.astype(np.float32)
        p_min, p_max = p.min(), p.max()
        
        # 如果已经在[0,1]范围内，直接使用（不做归一化）
        if p_min >= 0.0 and p_max <= 1.0:
            norm_pred_list.append(p)
            continue
        
        # 如果是[-1,1]，先映射到[0,1]
        if p_min >= -1.0 and p_max <= 1.0 and p_min < 0.0:
            p = (p + 1.0) / 2.0
            p_min, p_max = p.min(), p.max()
        
        # 如果值域不在[0,1]，才做min-max归一化
        if p_max > p_min:
            p = (p - p_min) / (p_max - p_min)
        else:
            p = np.zeros_like(p, dtype=np.float32)
        norm_pred_list.append(p)
    
    # ... 其余代码保持不变
    # 2) 扫描阈值，只在归一化后的图上做比较
    final_accuracy_all = []
    thresholds = np.linspace(0, 1, 101)
    for thresh in thresholds:
        statistics = []
        for p, gt in zip(norm_pred_list, gt_list):
            gt_img = (gt / 255).astype("uint8")
            pred_img = (p >= thresh).astype(np.uint8)
            statistics.append(get_statistics(pred_img, gt_img))

        tp = np.sum([v[0] for v in statistics])
        fp = np.sum([v[1] for v in statistics])
        fn = np.sum([v[2] for v in statistics])

        p_acc = 1.0 if tp == 0 and fp == 0 else tp / (tp + fp)
        r_acc = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
        f_acc = 0.0 if (p_acc + r_acc) == 0 else 2 * p_acc * r_acc / (p_acc + r_acc)
        final_accuracy_all.append([thresh, p_acc, r_acc, f_acc])

    return final_accuracy_all


def cal_semantic_metrics(pred_list, gt_list, thresh_step=0.01, num_cls=2):
    final_accuracy_all = []

    for thresh in np.arange(0.0, 1.0, thresh_step):
        print(thresh)
        global_accuracy_cur = []
        statistics = []

        for pred, gt in zip(pred_list, gt_list):
            gt_img = (gt / 255).astype("uint8")
            # 这里假定 pred 已经是 [0,1] 范围的概率图，直接用 > thresh
            pred_img = (pred > thresh).astype("uint8")
            # calculate each image
            global_accuracy_cur.append(cal_global_acc(pred_img, gt_img))
            statistics.append(get_statistics(pred_img, gt_img, num_cls))

        # get global accuracy with corresponding threshold: (TP+TN)/all_pixels
        global_acc = np.sum([v[0] for v in global_accuracy_cur]) / np.sum(
            [v[1] for v in global_accuracy_cur]
        )

        # get tp, fp, fn
        counts = []
        for i in range(num_cls):
            tp = np.sum([v[i][0] for v in statistics])
            fp = np.sum([v[i][1] for v in statistics])
            fn = np.sum([v[i][2] for v in statistics])
            counts.append([tp, fp, fn])

        # calculate mean accuracy
        mean_acc = np.sum([v[0] / (v[0] + v[2]) for v in counts]) / num_cls
        # calculate mean iou
        mean_iou_acc = np.sum([v[0] / (np.sum(v)) for v in counts]) / num_cls
        final_accuracy_all.append([thresh, global_acc, mean_acc, mean_iou_acc])

    return final_accuracy_all


def thred_half(src_img_list, tgt_img_list):
    Precision, Recall, F_score = prf_metrics(src_img_list, tgt_img_list)
    Global_Accuracy, Class_Average_Accuracy, Mean_IOU = segment_metrics(
        src_img_list, tgt_img_list
    )
    print(
        "Global Accuracy:{}, Class Average Accuracy:{}, Mean IOU:{}, Precision:{}, Recall:{}, F score:{}".format(
            Global_Accuracy,
            Class_Average_Accuracy,
            Mean_IOU,
            Precision,
            Recall,
            F_score,
        )
    )


def get_statistics(pred, gt):
    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    return [tp, fp, fn]


def cal_OIS_metrics(pred_list, gt_list, thresh_step=0.01):
    final_F1_list = []
    for pred, gt in zip(pred_list, gt_list):
        p_acc_list = []
        r_acc_list = []
        F1_list = []
        for thresh in np.arange(0.0, 1.0, thresh_step):
            gt_img = (gt / 255).astype("uint8")

            # OIS
            pred_img = (pred > thresh).astype("uint8")

            # pred_img = (pred / 255 > thresh).astype('uint8')
            tp, fp, fn = get_statistics(pred_img, gt_img)
            p_acc = 1.0 if tp == 0 and fp == 0 else tp / (tp + fp)
            if tp + fn == 0:
                r_acc = 0
            else:
                r_acc = tp / (tp + fn)
            if p_acc + r_acc == 0:
                F1 = 0
            else:
                F1 = 2 * p_acc * r_acc / (p_acc + r_acc)

            p_acc_list.append(p_acc)
            r_acc_list.append(r_acc)
            F1_list.append(F1)

        assert len(p_acc_list) == 100, "p_acc_list is not 100"
        assert len(r_acc_list) == 100, "r_acc_list is not 100"
        assert len(F1_list) == 100, "F1_list is not 100"

        max_F1 = np.max(np.array(F1_list))
        final_F1_list.append(max_F1)

    final_F1 = np.sum(np.array(final_F1_list)) / len(final_F1_list)
    return final_F1


def cal_ODS_metrics(pred_list, gt_list, thresh_step=0.01):
    save_data = {
        "ODS": [],
    }
    final_ODS = []
    for thresh in np.arange(0.0, 1.0, thresh_step):
        ODS_list = []
        for pred, gt in zip(pred_list, gt_list):
            gt_img = (gt / 255).astype("uint8")

            # ODS
            pred_img = (pred > thresh).astype("uint8")

            # pred_img = (pred / 255 > thresh).astype('uint8')
            tp, fp, fn = get_statistics(pred_img, gt_img)
            # calculate precision
            p_acc = 1.0 if tp == 0 and fp == 0 else tp / (tp + fp)
            if tp + fn == 0:
                r_acc = 0
            else:
                r_acc = tp / (tp + fn)
            if p_acc + r_acc == 0:
                F1 = 0
            else:
                F1 = 2 * p_acc * r_acc / (p_acc + r_acc)
            ODS_list.append(F1)

        ave_F1 = np.mean(np.array(ODS_list))
        final_ODS.append(ave_F1)
    ODS = np.max(np.array(final_ODS))
    return ODS


def cal_mIoU_metrics(pred_list, gt_list, thresh_step=0.01, pred_imgs_names=None, gt_imgs_names=None, fixed_thresh=None):
    final_iou = []
    threshs = ([fixed_thresh] if fixed_thresh is not None
               else np.arange(0.0, 1.0, thresh_step))
    for thresh in threshs:
        iou_list = []
        for i, (pred, gt) in enumerate(zip(pred_list, gt_list)):
            gt_img = (gt / 255).astype("uint8")
            # 同样假定 pred 为 [0,1] 概率图
            pred_img = (pred > thresh).astype("uint8")
            TP = np.sum((pred_img == 1) & (gt_img == 1))
            TN = np.sum((pred_img == 0) & (gt_img == 0))
            FP = np.sum((pred_img == 1) & (gt_img == 0))
            FN = np.sum((pred_img == 0) & (gt_img == 1))
            if (FN + FP + TP) <= 0:
                iou = 0
            else:
                iou_1 = TP / (FN + FP + TP)
                iou_0 = TN / (FN + FP + TN)
                iou = (iou_1 + iou_0) / 2
            iou_list.append(iou)
        ave_iou = np.mean(np.array(iou_list))
        final_iou.append(ave_iou)
    if fixed_thresh is not None:
        return float(final_iou[0])
    mIoU = np.max(np.array(final_iou))
    return mIoU


def imread(path, load_size=0, load_mode=cv2.IMREAD_GRAYSCALE, convert_rgb=False, thresh=-1):
    im = cv2.imread(path, load_mode)
    if convert_rgb:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if load_size > 0:
        im = cv2.resize(im, (load_size, load_size), interpolation=cv2.INTER_CUBIC)
    if thresh > 0:
        _, im = cv2.threshold(im, thresh, 255, cv2.THRESH_BINARY)
    return im


def get_image_pairs(data_dir, suffix_gt="lab", suffix_pred="pre"):
    gt_list = glob.glob(os.path.join(data_dir, f"*{suffix_gt}.png"))
    pred_imgs, gt_imgs = [], []
    pred_imgs_names, gt_imgs_names = [], []
    for gt_path in gt_list:
        root = gt_path.replace(f"_{suffix_gt}.png", "")
        npy_path = root + f"_{suffix_pred}.npy"
        png_path = root + f"_{suffix_pred}.png"

        # 优先用概率图；没有 .npy 时，对 PNG 做归一化，得到 [0,1] 概率图
        if os.path.exists(npy_path):
            pred = np.load(npy_path).astype(np.float32)  # float 概率图（[0,1] 或 [-1,1]）
        elif os.path.exists(png_path):
            pred = imread(png_path).astype(np.float32) / 255.0  # 归一化到 [0,1]
        else:
            raise FileNotFoundError(f"预测文件不存在: {npy_path} or {png_path}")

        gt = imread(gt_path, thresh=127)  # 二值化标签

        pred_imgs.append(pred)
        gt_imgs.append(gt)
        pred_imgs_names.append(npy_path if os.path.exists(npy_path) else png_path)
        gt_imgs_names.append(gt_path)
    return pred_imgs, gt_imgs, pred_imgs_names, gt_imgs_names


def eval(log_eval, results_dir, epoch):
    suffix_gt = "lab"
    suffix_pred = "pre"
    log_eval.info(results_dir)
    log_eval.info("checkpoints -> " + results_dir)
    src_img_list, tgt_img_list, pred_imgs_names, gt_imgs_names = get_image_pairs(
        results_dir, suffix_gt, suffix_pred
    )
    assert len(src_img_list) == len(tgt_img_list)
    final_accuracy_all = cal_prf_metrics(src_img_list, tgt_img_list)
    final_accuracy_all = np.array(final_accuracy_all)
    Precision_list, Recall_list, F_list = (
        final_accuracy_all[:, 1],
        final_accuracy_all[:, 2],
        final_accuracy_all[:, 3],
    )
    # ===== 每次 eval 都在 results_dir 下保存一个对应的 .prf 文件 =====
    # 文件名使用结果目录名，例如 results_0 -> results_0.prf
    prf_name = os.path.basename(os.path.normpath(results_dir)) + ".prf"
    prf_path = os.path.join(results_dir, prf_name)
    data_io.save_results(final_accuracy_all, prf_path)
    log_eval.info(f"Saved PRF curve data -> {prf_path}")
    # ===== 主口径：固定阈值 0.4（与 SCSegamba 原文一致） =====
    FIXED_THRESH = 0.4
    mIoU = cal_mIoU_metrics(
        src_img_list,
        tgt_img_list,
        pred_imgs_names=pred_imgs_names,
        gt_imgs_names=gt_imgs_names,
        fixed_thresh=FIXED_THRESH,
    )
    # ===== 参考口径：最优阈值（旧行为，保留对照） =====
    mIoU_opt = cal_mIoU_metrics(
        src_img_list,
        tgt_img_list,
        pred_imgs_names=pred_imgs_names,
        gt_imgs_names=gt_imgs_names,
    )
    ODS = cal_ODS_metrics(src_img_list, tgt_img_list)
    OIS = cal_OIS_metrics(src_img_list, tgt_img_list)

    th = final_accuracy_all[:, 0]
    idx_fix = int(np.argmin(np.abs(th - FIXED_THRESH)))
    max_idx = int(np.argmax(F_list))

    log_eval.info("--- threshold = 0.4 (主口径，论文用这个) ---")
    log_eval.info("mIoU -> " + str(mIoU))
    log_eval.info("ODS -> " + str(ODS))
    log_eval.info("OIS -> " + str(OIS))
    log_eval.info("F1 -> " + str(F_list[idx_fix]))
    log_eval.info("Precision -> " + str(Precision_list[idx_fix]))
    log_eval.info("Recall -> " + str(Recall_list[idx_fix]))
    log_eval.info("--- 参考：最优阈值 (旧口径，仅供对照) ---")
    log_eval.info("mIoU_opt -> " + str(mIoU_opt))
    log_eval.info("F1_opt -> " + str(F_list[max_idx]))
    log_eval.info("eval finish!")

    return {
        "epoch": epoch,
        "mIoU": mIoU,
        "mIoU_opt": mIoU_opt,
        "ODS": ODS,
        "OIS": OIS,
        "F1": F_list[idx_fix],
        "F1_opt": F_list[max_idx],
        "Precision": Precision_list[idx_fix],
        "Recall": Recall_list[idx_fix],
    }


if __name__ == "__main__":
    suffix_gt = "lab"
    suffix_pred = "pre"
    # 这里把 other_eval.py 里的路径换成你当前工程下的示例路径
    results_dir = "./results/2026_02_02_42_Model:CTCRACKSEG_->DeepCrack/results_best"
    output_dir_root = "./results/2026_02_02_42_Model:CTCRACKSEG_->DeepCrack/results_best"
    output_path = os.path.join(output_dir_root, "DeepCrack.prf")

    logging.info(results_dir)
    src_img_list, tgt_img_list, pred_imgs_names, gt_imgs_names = get_image_pairs(
        results_dir, suffix_gt, suffix_pred
    )
    assert len(src_img_list) == len(tgt_img_list)
    final_accuracy_all = cal_prf_metrics(src_img_list, tgt_img_list)

    # 将 PR 曲线写入 .prf 文件（与 other_eval.py 的用法一致）
    os.makedirs(output_dir_root, exist_ok=True)
    data_io.save_results(final_accuracy_all, output_path)

    final_accuracy_all = np.array(final_accuracy_all)
    Precision_list, Recall_list, F_list = (
        final_accuracy_all[:, 1],
        final_accuracy_all[:, 2],
        final_accuracy_all[:, 3],
    )
    mIoU = cal_mIoU_metrics(
        src_img_list,
        tgt_img_list,
        pred_imgs_names=pred_imgs_names,
        gt_imgs_names=gt_imgs_names,
    )
    ODS = cal_ODS_metrics(src_img_list, tgt_img_list)
    OIS = cal_OIS_metrics(src_img_list, tgt_img_list)
    print("mIoU -> " + str(mIoU))
    print("ODS -> " + str(ODS))
    print("OIS -> " + str(OIS))
    # print("F1 -> " + str(F_list[0]))
    # print("P -> " + str(Precision_list[0]))
    # print("R -> " + str(Recall_list[0]))
    max_idx = int(np.argmax(F_list))
    log_eval.info("F1 -> " + str(F_list[max_idx]))
    log_eval.info("P -> " + str(Precision_list[max_idx]))
    log_eval.info("R -> " + str(Recall_list[max_idx]))
    print("eval finish!")

