# Cross-Domain Transfer and Evaluation Pitfalls for Crack Segmentation (code)

Code for the paper **"Cross-domain transfer and evaluation pitfalls for crack segmentation
with state-space models"**.

This repository reproduces every experiment in the paper on top of the SCSegamba backbone:
the eight-configuration ablation, the fixed-threshold evaluation protocol, the breakage-rate
metric, the 3x3 cross-domain transfer matrix, and the domain-adaptation baselines.

## What is inside

```
main.py                  training + evaluation entry (SCSegamba and its variants)
engine.py                one-epoch training loop
models/                  SCSegamba decoder, MFS head, and the evaluated modules
mmcls/                   the SAVSS backbone (from upstream SCSegamba, Apache 2.0)
datasets/                CrackDataset and preprocessing (512x512, 7:1:2 splits)
eval/                    fixed-threshold evaluation (mIoU / F1 / P / R)
experiments/             metrics and analysis scripts (see below)
util/                    logging utilities
```

## Evaluated configurations (all flags, default off)

| Flag | What it does |
|---|---|
| (none) | Baseline SCSegamba |
| `--use_snakeconv` | Snake convolution (SnakeConv) inside SAVSS |
| `--use_pen` | Progressive-expansion block (PEN) |
| `--edge_aux` | Auxiliary edge head (training only) |
| `--kan_head` | Learnable-basis output head (KAN) |
| `--cli_weight 0.3` | clDice topology loss |
| `--baw_weight 1.0` | Bottleneck-weighted loss |

## Requirements

- Python 3.11
- PyTorch 2.4.1 (CUDA 12.1), torchvision 0.19.1
- `mamba-ssm` 2.2.2 (the SAVSS backbone needs the selective-scan CUDA kernel)
- `mmcv`, `numpy`, `opencv-python`, `Pillow`, `matplotlib`, `tqdm`

See `requirements.txt`. `mamba-ssm` must match the installed CUDA and PyTorch version.

## Data preparation

Download the three public benchmarks and place them under `data/` with the official 7:1:2
train/validation/test splits, named with the `_O` suffix:

```
data/
├── DeepCrack_O/{train_img,train_lab,val_img,val_lab,test_img,test_lab}
├── Crack500_O/{...}
└── CrackMap_O/{...}
```

- DeepCrack: https://github.com/yhlleo/DeepCrack
- Crack500: https://github.com/fyangneil/pavement-crack-detection
- CrackMap: from its original publication

The `_O` directories use the official splits; non-`_O` directories are the legacy 7:3 splits
and are not used in the paper.

## Reproducing the results

### 1. Baseline and module variants (Table 2)

```bash
python main.py --dataset_path "./data/DeepCrack_O" --epochs 50 --num_threads 8
python main.py --dataset_path "./data/DeepCrack_O" --epochs 50 --num_threads 8 --use_snakeconv
python main.py --dataset_path "./data/DeepCrack_O" --epochs 50 --num_threads 8 --edge_aux
# ... and so on for --use_pen, --kan_head, --cli_weight, --baw_weight
```

Each run selects the best checkpoint on the validation split and evaluates once on the test
split at a fixed threshold of 0.4.

### 2. Fixed-threshold evaluation (Table 3, Fig. 3)

```bash
python experiments/fast_metrics.py results/<run>/test_final
```

### 3. Breakage-rate metric (Table 4, Fig. 4)

```bash
python experiments/breakage_eval.py
python experiments/paired_breakage.py
```

### 4. Cross-domain transfer matrix (Table 5)

```bash
python experiments/cross_matrix.py \
    --dc <DeepCrack checkpoint> \
    --cm <CrackMap checkpoint> \
    --c5 <Crack500 checkpoint>
```

### 5. Domain-adaptation baselines (Table 6)

```bash
python experiments/fda_rerun.py      # Fourier domain adaptation
python experiments/selftrain.py      # self-training
python experiments/fewshot.py        # few-shot fine-tuning
```

### 6. Complexity (Table 7)

```bash
python experiments/bench_cost.py
```

## Protocol summary

- Backbone: SCSegamba (3.05 M parameters), input 512x512
- Loss: BCE 0.8333 + Dice 0.1667 (Dice:BCE = 1:5)
- Optimizer: AdamW, lr 5e-4, PolyLR, weight decay 0.01, 50 epochs, batch size 1, seed 42
- Model selection: validation split only; test split evaluated once
- Main metric: mIoU / F1 at a fixed threshold of 0.4

## Citation

If you use this code, please cite the paper (citation to be added after publication).

## License

Apache License 2.0 (see LICENSE). The SAVSS backbone in `mmcls/` originates from the upstream
SCSegamba repository, which is also Apache 2.0.
