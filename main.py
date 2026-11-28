

import os
# 设置CUDA可见设备，指定使用GPU 0
import argparse
import datetime
import random
import time
from pathlib import Path
import numpy as np
import torch
import util.misc as utils
from engine import train_one_epoch
from models import build_model
from datasets import create_dataset
import cv2
from eval.evaluate import eval
from util.logger import get_logger
from tqdm import tqdm
from mmengine.optim.scheduler.lr_scheduler import PolyLR


def get_args_parser():
    """
    创建命令行参数解析器
    定义训练过程中需要的所有超参数和配置选项
    Returns:
        argparse.ArgumentParser: 配置好的参数解析器
    """
    parser = argparse.ArgumentParser('SCSEGAMBA FOR CRACK', add_help=False)

    # 损失函数权重配置
    parser.add_argument('--BCELoss_ratio', default=0.83, type=float,
                        help='Weight ratio for Binary Cross Entropy Loss (0.0-1.0), should sum to 1 with DiceLoss_ratio')
    parser.add_argument('--DiceLoss_ratio', default=0.17, type=float,
                        help='Weight ratio for Dice Loss (0.0-1.0), should sum to 1 with BCELoss_ratio')
    parser.add_argument('--Norm_Type', default='GN', type=str,
                        help='Normalization layer type [GN|BN], GN=GroupNorm')
    parser.add_argument('--dataset_path', default="../data/DeepCrack_O",
                        help='Root directory path for dataset')
    parser.add_argument('--batch_size_train', type=int, default=1,
                        help='Number of samples per training batch (affects memory usage)')
    parser.add_argument('--batch_size_test', type=int, default=1,
                        help='Number of samples per batch')
    parser.add_argument('--lr_scheduler', type=str, default='PolyLR',
                        help='Learning rate scheduler type [PolyLR|StepLR|CosLR]')
    parser.add_argument('--lr', default=5e-4, type=float,
                        help='Initial learning rate (base value for schedulers)')
    parser.add_argument('--min_lr', default=1e-6, type=float,
                        help='Minimum learning rate for PolyLR')
    parser.add_argument('--weight_decay', default=0.01, type=float,  #防止模型过拟合（Overfitting）
                        help='Weight decay coefficient for regularization')
    parser.add_argument('--epochs', default=50, type=int,
                        help='Total number of training epochs to run')
    parser.add_argument('--start_epoch', default=0, type=int,
                        help='Manual epoch number to start training (useful for resuming)')
    parser.add_argument('--lr_drop', default=30, type=int,
                        help='Epoch interval for dropping learning rate in StepLR scheduler')
    parser.add_argument('--sgd', action='store_true',
                        help='Use SGD optimizer instead of default AdamW')
    parser.add_argument('--use_pen', action='store_true',
                        help='用 PEN 渐进扩张神经元块替换 SAVSS 中的 GBC')
    parser.add_argument('--edge_aux', action='store_true',
                        help='边缘辅助监督（仅训练，推理无开销）')
    parser.add_argument('--edge_weight', type=float, default=0.3,
                        help='边缘损失权重')
    parser.add_argument('--kan_head', action='store_true',
                        help='KAN 风格可学习样条输出头')
    parser.add_argument('--baw_weight', type=float, default=0.0,
                        help='瓶颈感知加权强度，0 表示关闭（只是开关，权重恒为1）')
    parser.add_argument('--baw_beta', type=float, default=0.5,
                        help='细化权重指数：越大越偏向细裂缝')
    parser.add_argument('--baw_gamma', type=float, default=0.5,
                        help='小连通域权重指数')
    parser.add_argument('--cli_weight', type=float, default=0.0,
                        help='clDice 拓扑损失权重，0 表示关闭')
    parser.add_argument('--cli_downsample', type=int, default=4,
                        help='clDice 计算前的降采样倍数，4 约为原速 1/37')
    parser.add_argument('--cli_iters', type=int, default=8,
                        help='软骨架迭代次数')
    parser.add_argument('--snakeconv_stages', type=int, default=2,
                        help='使用 SnakeConv 的前 N 个 stage（共 4 个，默认 2）')
    parser.add_argument('--use_snakeconv', action='store_true',
                        help='用蛇形卷积 SnakeConv 替换 SAVSS 中的 GBC（默认关闭）')
    parser.add_argument('--save_all', action='store_true',
                        help='每个 epoch 也保存 checkpoint（默认只保留最优权重，省磁盘）')
    parser.add_argument('--output_dir', default='./checkpoints/weights',
                        help='Directory to save model checkpoints')
    parser.add_argument('--device', default='cuda',
                        help='Computation device [cuda|cpu] for training/inference')
    parser.add_argument('--seed', default=42, type=int,
                        help='Random seed')
    parser.add_argument('--dataset_mode', type=str, default='crack',
                        help='Dataset mode selector')
    parser.add_argument('--serial_batches', action='store_true',
                        help='Disable random shuffling and use sequential batch sampling if enabled')
    parser.add_argument('--num_threads', default=1, type=int,
                        help='Number of subprocesses for data loading')
    parser.add_argument('--phase', type=str, default='train',
                        help='Runtime phase selector')
    # 图像预处理配置
    parser.add_argument('--load_width', type=int, default=512,
                        help='Input image width for preprocessing (will be resized)')
    parser.add_argument('--load_height', type=int, default=512,
                        help='Input image height for preprocessing (will be resized)')
    ####################
    parser.add_argument('--model_name', type=str, default='SCSEGAMBA',
                    help='Model name [SCSEGAMBA|DeepCrack]')
    ####################
    return parser

def run_inference(model, criterion, args, device, log_test, save_root, phase):
    """在指定 phase（'val' / 'test'）上跑一遍推理，落盘 *_pre.npy 与可视化 png。

    只做前向与结果保存，指标计算由调用方的 eval() 负责；
    训练相关的一切（优化器、调度器、checkpoint）都不在此函数内。
    """
    args.phase = phase
    args.batch_size = args.batch_size_test
    dl = create_dataset(args)

    if not os.path.isdir(save_root):
        os.makedirs(save_root)

    pbar = tqdm(total=len(dl), desc=f"[{phase}]")
    with torch.no_grad():
        model.eval()
        for batch_idx, (data) in enumerate(dl):
            x = data["image"]
            target = data["label"]
            if device != 'cpu':
                x, target = x.cuda(), target.to(dtype=torch.int64).cuda()

            out = model(x)
            if isinstance(out, tuple):   # 边缘辅助头输出，推理只用 mask
                out = out[0]
            loss = criterion(out, target.float())

            target_np = target[0, 0, ...].cpu().numpy()
            out_np = out[0, 0, ...].cpu().numpy()
            root_name = data["A_paths"][0].split("/")[-1][0:-4]

            # 0~1 概率图；evaluate.py 会优先读取 *_pre.npy
            prob = 1 / (1 + np.exp(-out_np))
            np.save(os.path.join(save_root, f"{root_name}_pre.npy"), prob.astype(np.float32))

            target_vis = 255 * (target_np / np.max(target_np) if np.max(target_np) > 0 else target_np)
            out_vis = (prob * 255).astype(np.uint8)

            log_test.info('-' * 94)
            log_test.info("loss -> " + str(loss))
            log_test.info(str(os.path.join(save_root, "{}_lab.png".format(root_name))))
            log_test.info(str(os.path.join(save_root, "{}_pre.png".format(root_name))))
            log_test.info('-' * 94)

            cv2.imwrite(os.path.join(save_root, "{}_lab.png".format(root_name)), target_vis)
            cv2.imwrite(os.path.join(save_root, "{}_pre.png".format(root_name)), out_vis)
            pbar.set_description(f"[{phase}] Loss: {loss.item():.4f}")
            pbar.update(1)
    pbar.close()


def main(args):
    """
    主训练函数
    执行完整的模型训练、测试和评估流程
    
    Args:
        args: 解析后的命令行参数
    """
    # 创建检查点保存路径
    checkpoints_path = "./checkpoints"
    cur_time = time.strftime('%Y_%m_%d_%H:%M:%S', time.localtime(time.time()))
    # dataset_name = (args.dataset_path).split('/')[-1]
    # process_folder_path = os.path.join(checkpoints_path, cur_time + '_Dataset->' + dataset_name)
    # 改成
    # cur_time = time.strftime('%Y_%m_%d_%M', time.localtime(time.time())) #_%H:%M:%S
    dataset_name = (args.dataset_path).split('/')[-1]
    model_tag = args.model_name if hasattr(args, 'model_name') else 'SCSEGAMBA'
    run_name = f"{cur_time}_Model:{model_tag}_p{os.getpid()}_->{dataset_name}"
    process_folder_path = os.path.join(checkpoints_path, run_name)
    
    args.phase = 'train' # 训练阶段
    
    # 创建处理文件夹
    if not os.path.exists(process_folder_path):
        os.makedirs(process_folder_path)
    else:
        print("create process folder error!")

    # 初始化日志记录器
    log_train = get_logger(process_folder_path, 'train')
    log_test = get_logger(process_folder_path, 'test')
    log_eval = get_logger(process_folder_path, 'eval')

    # 记录训练参数
    log_train.info("args -> " + str(args))
    log_train.info("args: dataset -> " + str(args.dataset_path))
    log_train.info("args: BCELoss_ratio -> " + str(args.BCELoss_ratio))
    log_train.info("args: DiceLoss_ratio -> " + str(args.DiceLoss_ratio))
    print("args: BCELoss_ratio -> " + str(args.BCELoss_ratio))
    print("args: DiceLoss_ratio -> " + str(args.DiceLoss_ratio))

    # 设置设备和随机种子
    device = torch.device(args.device)
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # 构建模型和损失函数
    model, criterion = build_model(args)
    model.to(device)

    
   
    args.batch_size = args.batch_size_train
    train_dataLoader = create_dataset(args)
    dataset_size = len(train_dataLoader)
    print('The number of training images = %d' % dataset_size)
    log_train.info('The number of training images = %d' % dataset_size)

    # 配置优化器参数
    param_dicts = [
        {
            "params":
                [p for n, p in model.named_parameters()],
            "lr": args.lr,
        },
    ]
    
    # 选择优化器
    if args.sgd:
        print('use SGD!')
        optimizer = torch.optim.SGD(param_dicts, lr=args.lr, momentum=0.9,
                                    weight_decay=args.weight_decay)
    else:
        print('use AdamW!')
        optimizer = torch.optim.AdamW(param_dicts, lr=args.lr,
                                      weight_decay=args.weight_decay)

    # 配置学习率调度器
    if args.lr_scheduler == 'StepLR':
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)
    elif args.lr_scheduler == 'CosLR':
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=1e-5)
    elif args.lr_scheduler == 'PolyLR':
        lr_scheduler = PolyLR(optimizer, eta_min=args.min_lr, begin=args.start_epoch, end=args.epochs)
    else:
        raise ValueError(f"Unsupported lr_scheduler: {args.lr_scheduler}")
    
    # 创建输出目录
    # output_dir = args.output_dir + '/' + cur_time + '_Dataset->' + dataset_name
    # 改成
    output_dir = args.output_dir + '/' + run_name
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_dir = Path(output_dir)
    results_path = run_name

    print("Start processing! ")
    log_train.info("Start processing! ")
    start_time = time.time()
    max_mIoU = 0  # 记录最佳mIoU值
    max_Metrics = {'epoch': 0, 'mIoU': 0, 'ODS': 0, 'OIS': 0, 'F1': 0, 'Precision': 0, 'Recall': 0}

    # 开始训练循环
    for epoch in range(args.start_epoch, args.epochs):
        print("---------------------------------------------------------------------------------------")
        print("training epoch start -> ", epoch)
        
        # 训练一个epoch
        train_one_epoch(model, criterion, train_dataLoader, optimizer, epoch, args, log_train)
        lr_scheduler.step()
        
        # 保存模型检查点
        # 说明：根目录磁盘已满时（df -h 100%），逐 epoch 保存会很快撑爆空间。
        # 策略：每个 epoch 只覆盖保存最新 checkpoint.pth；额外的历史 checkpoint 按间隔保存。
        # 默认只保存最优权重（checkpoint_best.pth），避免磁盘被逐轮快照占满
        if args.output_dir and getattr(args, 'save_all', False):
            checkpoint_paths = [output_dir / 'checkpoint.pth']
            # 默认每 10 个 epoch 额外保存一次历史权重（可按需调整）
            if (epoch + 1) % 10 == 0:
                checkpoint_paths.append(output_dir / f'checkpoint{epoch}.pth')
            for checkpoint_path in checkpoint_paths:
                utils.save_on_master({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'args': args,
                }, checkpoint_path)
        print("training epoch finish -> ", epoch)
        print("---------------------------------------------------------------------------------------")

        # ===== 每轮在验证集上评估，用于选择最优模型（避免测试集泄漏）=====
        print("validating epoch start -> ", epoch)
        save_root = f'./results/{results_path}/val_epoch_' + str(epoch)
        run_inference(model, criterion, args, device, log_test, save_root, phase='val')
        print("validating epoch finish -> ", epoch)

        log_test.info("model -> " + str(epoch) + " test finish!")
        log_test.info('----------------------------------------------------------------------------------------------')
        print("testing epoch finish -> ", epoch)
        print("---------------------------------------------------------------------------------------")

        # 开始评估阶段
        print("evalauting epoch start -> ", epoch)
        metrics = eval(log_eval, save_root, epoch)
        for key, value in metrics.items():
            print(str(key) + ' -> ' + str(value))
        
        # 更新最佳模型
        if(max_mIoU < metrics['mIoU']):
            max_Metrics = metrics
            max_mIoU = metrics['mIoU']
            checkpoint_paths = [output_dir / f'checkpoint_best.pth']
            for checkpoint_path in checkpoint_paths:
                utils.save_on_master({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'args': args,
                }, checkpoint_path)
            log_train.info("\nupdate and save best model -> " + str(epoch))
            print("\nupdate and save best model -> ", epoch)

        print("evalauting epoch finish -> ", epoch)
        print('\nmax_mIoU -> ' + str(max_Metrics['mIoU']) + '\nmax Epoch -> ' + str(max_Metrics['epoch']))
        print("---------------------------------------------------------------------------------------")

        log_eval.info("evalauting epoch finish -> " + str(epoch))
        log_eval.info('\nmax_mIoU -> ' + str(max_Metrics['mIoU']) + '\nmax Epoch -> ' + str(max_Metrics['epoch']))
        log_eval.info("---------------------------------------------------------------------------------------")

    # ===== 训练结束：用验证集上最优的权重，在测试集上评一次（论文报告的就是这个）=====
    best_path = output_dir / 'checkpoint_best.pth'
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt['model'])
        best_epoch = ckpt.get('epoch', max_Metrics.get('epoch'))
        save_root = f'./results/{results_path}/test_final'
        run_inference(model, criterion, args, device, log_test, save_root, phase='test')
        final_metrics = eval(log_eval, save_root, best_epoch)
        log_eval.info('===== FINAL TEST [TEST SET] 论文报告这一组 (best-val epoch %s) =====' % best_epoch)
        print('===== FINAL TEST [TEST SET] 论文报告这一组 (best-val epoch %s) =====' % best_epoch)
        for k, v in final_metrics.items():
            log_eval.info('%s -> %s' % (k, v))
            print('%s -> %s' % (k, v))
    else:
        log_eval.info('WARNING: checkpoint_best.pth not found, skip final test')
        print('WARNING: checkpoint_best.pth not found, skip final test')

    # 记录最终的最佳指标
    log_eval.info('===== BEST-VAL SUMMARY [VAL SET] 仅参考，不要写进论文 =====')
    for key, value in max_Metrics.items():
        log_eval.info(str(key) + ' -> ' + str(value))
    log_eval.info('\nmax_mIoU -> ' + str(max_Metrics['mIoU']) + '\nmax Epoch -> ' + str(max_Metrics['epoch']))

    # 计算并记录总训练时间
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Process time {}'.format(total_time_str))
    log_train.info('Process time {}'.format(total_time_str))


if __name__ == '__main__':
    # 程序入口点
    parser = argparse.ArgumentParser('SCSEGAMBA FOR CRACK', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
