"""Measure parameters, FLOPs and inference speed for each configuration.

FLOPs: torch.utils.flop_counter (PyTorch >= 2.1); custom mamba kernels
may not be counted, so treat the number as a lower bound for conv/matmul.

Usage: python experiments/bench_cost.py
"""

import sys
import time

import torch

sys.path.insert(0, ".")

from models.decoder import build  # noqa: E402

CONFIGS = [
    ("Baseline", {}),
    ("SnakeConv", {"use_snakeconv": True}),
    ("Edge", {"edge_aux": True}),
    ("PEN", {"use_pen": True}),
    ("KAN", {"kan_head": True}),
    ("clDice", {"cli_weight": 0.3}),
    ("BAW", {"baw_weight": 1.0}),
]


def make_args(kw):
    from types import SimpleNamespace
    d = dict(
        device="cuda", model_name="SCSEGAMBA", load_width=512, load_height=512,
        BCELoss_ratio=0.8333, DiceLoss_ratio=0.1667, dataset_mode="crack",
        use_snakeconv=False, snakeconv_stages=2, cli_weight=0.0, cli_iters=8,
        cli_downsample=4, baw_weight=0.0, baw_beta=0.5, baw_gamma=0.5,
        edge_weight=0.3, edge_aux=False, kan_head=False, use_pen=False,
    )
    d.update(kw)
    return SimpleNamespace(**d)


def measure(name, kw, iters=30):
    net, _ = build(make_args(kw))
    net.cuda().eval()
    params = sum(p.numel() for p in net.parameters()) / 1e6

    x = torch.randn(1, 3, 512, 512, device="cuda")

    # ---- FLOPs ----
    gflops = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            net(x)
        gflops = fc.get_total_flops() / 1e9
    except Exception as e:
        print("   FLOPs 统计失败:", type(e).__name__, str(e)[:50])

    # ---- 速度 ----
    with torch.no_grad():
        for _ in range(5):
            net(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            net(x)
        torch.cuda.synchronize()
        ms = (time.time() - t0) / iters * 1000

    torch.cuda.empty_cache()
    return params, gflops, ms


def main():
    print("%-10s %9s %11s %9s %8s" % ("config", "params(M)", "FLOPs(G)", "ms/img", "FPS"))
    print("-" * 54)
    rows = []
    for name, kw in CONFIGS:
        p, g, ms = measure(name, kw)
        rows.append((name, p, g, ms))
        gs = "%.1f" % g if g else "n/a"
        print("%-10s %9.4f %11s %9.1f %8.1f" % (name, p, gs, ms, 1000.0 / ms))


if __name__ == "__main__":
    main()
