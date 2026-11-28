"""PR 曲线绘制（自动发现版，替代 draw.py 里硬编码 target_order 的写法）

与 draw.py 的区别
-----------------
1. 自动扫描目录下所有 .prf，不需要再手工维护 target_order 列表
2. 图例按最优 F1 降序排列，一眼看出谁在前
3. 支持一张图里画多个数据集（--subplots）
4. 同时输出一张 CSV 指标表（F1/ODS/OIS 的近似值），方便直接贴进论文

用法
----
    python experiments/plot_pr.py --data_dir DeepCrack_prf --out figures/pr/deepcrack_pr.png
    python experiments/plot_pr.py --data_dir DeepCrack_prf Crack500_prf --subplots
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.linestyle": "-.",
    "grid.alpha": 0.5,
    "axes.prop_cycle": cycler(color=[
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
        "#bcbd22", "#17becf", "#393b79", "#8c6d31",
    ]),
})


def load_prf(path):
    """读取 .prf：每行 thresh \t P \t R \t F"""
    th, p, r, f = [], [], [], []
    with open(path, "r") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            th.append(float(parts[0]))
            p.append(float(parts[1]))
            r.append(float(parts[2]))
            f.append(float(parts[3]))
    return np.array(th), np.array(p), np.array(r), np.array(f)


def scan(data_dir, exclude=()):
    """返回 {名称: (P, R, F, bestF)}"""
    files = sorted(glob.glob(os.path.join(data_dir, "*.prf")))
    curves = {}
    for fp in files:
        name = os.path.splitext(os.path.basename(fp))[0]
        if name in exclude:
            continue
        _th, p, r, f = load_prf(fp)
        if len(f) == 0:
            continue
        curves[name] = (p, r, f, float(np.max(f)))
    # 按最优 F1 降序
    return dict(sorted(curves.items(), key=lambda kv: kv[1][3], reverse=True))


def draw(ax, curves, title=None, legend_loc="lower left"):
    for name, (p, r, f, best) in curves.items():
        # 截断而非四舍五入，避免 0.8999 显示成 0.900 这种"虚高"
        best_trunc = int(best * 1000) / 1000.0
        ax.plot(r, p, lw=2, label=f"[F={best_trunc:.3f}] {name}")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    if title:
        ax.set_title(title)
    ax.legend(loc=legend_loc, frameon=True, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", nargs="+", required=True,
                    help="一个或多个 <Dataset>_prf 目录")
    ap.add_argument("--out", default=None, help="输出 png 路径")
    ap.add_argument("--subplots", action="store_true", help="多个数据集画成子图")
    ap.add_argument("--csv", default=None, help="同时导出指标表 CSV")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="不参与绘图的模型名，如 --exclude CrackFormer")
    args = ap.parse_args()

    exclude = set(args.exclude)
    all_curves = []
    for d in args.data_dir:
        if not os.path.isdir(d):
            print(f"[skip] 目录不存在: {d}")
            continue
        c = scan(d, exclude=exclude)
        if not c:
            print(f"[skip] 没有 .prf: {d}")
            continue
        all_curves.append((os.path.basename(d.rstrip("/")).replace("_prf", ""), c))

    if not all_curves:
        raise SystemExit("没有可画的曲线")

    if args.subplots and len(all_curves) > 1:
        n = len(all_curves)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.6))
        if n == 1:
            axes = [axes]
        for ax, (ds, curves) in zip(axes, all_curves):
            draw(ax, curves, title=ds)
        plt.tight_layout()
    else:
        fig, ax = plt.subplots(figsize=(5.2, 4.8))
        # 多目录时合并到一张图，名称前缀区分数据集
        merged = {}
        for ds, curves in all_curves:
            for name, v in curves.items():
                key = name if len(all_curves) == 1 else f"{name} ({ds})"
                merged[key] = v
        merged = dict(sorted(merged.items(), key=lambda kv: kv[1][3], reverse=True))
        draw(ax, merged)
        plt.tight_layout()

    out = args.out or "./figures/pr/pr_curve.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    print(f"已保存: {out}")

    # 指标表
    print(f"\n{'dataset':<12} {'model':<14} {'bestF':>7} {'F@0.5':>7} {'meanF':>7}")
    print("-" * 52)
    rows = []
    for ds, curves in all_curves:
        for name, (p, r, f, best) in curves.items():
            # F@0.5 取阈值最接近 0.5 的点；meanF 是阈值扫描的平均 F
            # 注意：真正的 OIS 需要逐图最优阈值，.prf 未保存逐图数据，故不给出
            _th, pp, rr, ff = load_prf(
                os.path.join([d for d in args.data_dir
                              if d.endswith(f"{ds}_prf")][0], f"{name}.prf"))
            idx = int(np.argmin(np.abs(_th - 0.5)))
            meanf = float(np.mean(ff))
            print(f"{ds:<12} {name:<14} {best:>7.4f} {ff[idx]:>7.4f} {meanf:>7.4f}")
            rows.append((ds, name, best, ff[idx], meanf))

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", encoding="utf-8") as fh:
            fh.write("dataset,model,bestF1,F@0.5,meanF\n")
            for r in rows:
                fh.write(",".join(str(x) for x in r) + "\n")
        print(f"指标表: {args.csv}")


if __name__ == "__main__":
    main()
