"""从 results/ 自动收集 .prf 文件，按模型名整理到 <Dataset>_prf/

背景
----
每次训练评估会在 results/<运行名>/results_N/results_N.prf 生成一条 PR 曲线数据。
旧流程是手工拷出来改名为 U-Net.prf / CSMamba.prf …，容易错、容易漏。
本脚本自动完成：扫描 -> 取每个模型最新一次 -> 复制并改名。

用法
----
    python experiments/collect_prf.py                      # 自动识别数据集
    python experiments/collect_prf.py --dataset DeepCrack
    python experiments/collect_prf.py --dry_run            # 只看不写
"""

import argparse
import os
import re
import shutil

# 模型开关名 -> 图例显示名（与 draw.py 的 target_order 保持一致）
DISPLAY = {
    "UNET": "U-Net",
    "DEEPCRACK": "DeepCrack",
    "FPHBN": "FPHBN",
    "SCSEGAMBA": "SCSegamba",
    "CTCRACKSEG": "CTCrackSeg",
    "SIMCRACK": "SimCrack",
    "MAMBAIR": "MambaIR",
    "MAMBAIRV2": "MambaIRV2",
    "MAMBAIR_V2": "MambaIRV2",
    "DTRCNET": "DTrCNet",
    "CSMAMBA": "CSMamba",
    "CRACKFORMER": "CrackFormer",
    "CTCNET": "CTCNet",
    "TRANSMUNET": "TransMUNet",
    "DSVMNET": "DSVM-Net",
    "OURS": "Ours",
}

# 图例顺序（未列出的排在最后，按 F1 降序）
ORDER = [
    "U-Net", "DeepCrack", "FPHBN", "SCSegamba", "CTCrackSeg", "SimCrack",
    "MambaIR", "MambaIRV2", "DTrCNet", "CSMamba", "CrackFormer", "CTCNet",
    "TransMUNet", "DSVM-Net", "Ours",
]


def parse_run_name(name):
    """从 '2026_11_10_09:53:48_Model:UNET_->DeepCrack' 解析 (模型, 数据集)"""
    m = re.search(r"Model:([A-Za-z0-9_]+)", name)
    # 运行名形如 ..._Model:UNET_->DeepCrack，正则会带上下划线，需去掉
    model = m.group(1).upper().rstrip("_") if m else "SCSEGAMBA"
    d = re.search(r"->([A-Za-z0-9_]+)\s*$", name)
    dataset = d.group(1) if d else None
    return model, dataset


def find_latest_runs(results_dir):
    """返回 {数据集: {模型: (mtime, prf路径)}}，每个模型只保留最新一次"""
    best = {}
    for run in os.listdir(results_dir):
        run_path = os.path.join(results_dir, run)
        if not os.path.isdir(run_path):
            continue
        model, dataset = parse_run_name(run)
        if dataset is None:
            continue
        prfs = []
        for root, _dirs, files in os.walk(run_path):
            for f in files:
                if f.endswith(".prf"):
                    prfs.append(os.path.join(root, f))
        if not prfs:
            continue
        # 优先级：test_final（论文口径） > results_0（旧版命名） > 其它
        # val_epoch_* 是选模型用的，不能当最终结果
        def rank(p):
            if "test_final" in p:
                return (0, p)
            if "results_0" in p:
                return (1, p)
            return (2, p)

        prfs.sort(key=rank)
        prf = prfs[0]
        mtime = os.path.getmtime(prf)
        ds = best.setdefault(dataset, {})
        if model not in ds or mtime > ds[model][0]:
            ds[model] = (mtime, prf)
    return best


def sort_key(name):
    return ORDER.index(name) if name in ORDER else len(ORDER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="./results")
    ap.add_argument("--dataset", default=None, help="只处理指定数据集，默认全部")
    ap.add_argument("--out_root", default=".", help="输出 <Dataset>_prf/ 的父目录")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.results):
        raise SystemExit(f"找不到 results 目录: {args.results}")

    best = find_latest_runs(args.results)
    if not best:
        raise SystemExit("results/ 里没有找到任何 .prf")

    for dataset in sorted(best):
        if args.dataset and dataset != args.dataset:
            continue
        models = best[dataset]
        out_dir = os.path.join(args.out_root, f"{dataset}_prf")
        if not args.dry_run:
            os.makedirs(out_dir, exist_ok=True)

        print(f"\n=== {dataset} -> {out_dir} ===")
        rows = []
        for model, (_mtime, prf) in models.items():
            display = DISPLAY.get(model, model)
            dst = os.path.join(out_dir, f"{display}.prf")
            rows.append((display, prf, dst))

        rows.sort(key=lambda r: sort_key(r[0]))
        for display, prf, dst in rows:
            if args.dry_run:
                print(f"  [dry] {display:<12} <- {prf}")
            else:
                shutil.copyfile(prf, dst)
                print(f"  {display:<12} <- {prf}")

        print(f"  共 {len(rows)} 条曲线")


if __name__ == "__main__":
    main()
