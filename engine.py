'''
Author: Hui Liu
Github: https://github.com/Karl1109
Email: liuhui@ieee.org
'''

from typing import Iterable
import torch
import time
from tqdm import tqdm

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                     epoch: int, args = None, logger = None):
    model.train()
    criterion.train()

    pbar = tqdm(total=len(data_loader.dataloader), desc=f"Initial Loss Fused: Pending")
    for i, data in enumerate(data_loader):
        samples = data['image'].to(torch.device(args.device))
        targets = data['label'].to(torch.device(args.device))

        output = model(samples)
        edge_out = None
        if isinstance(output, tuple):
            output, edge_out = output
        loss_final = criterion(output, targets.float())
        if edge_out is not None and getattr(args, 'edge_aux', False):
            t = targets.float()
            dil = torch.nn.functional.max_pool2d(t, 3, 1, 1)
            ero = -torch.nn.functional.max_pool2d(-t, 3, 1, 1)
            edge_gt = (dil - ero).clamp(0, 1)
            loss_edge = torch.nn.functional.binary_cross_entropy_with_logits(
                edge_out, edge_gt,
                pos_weight=torch.tensor([5.0], device=edge_out.device))
            loss_final = loss_final + getattr(args, 'edge_weight', 0.3) * loss_edge
        cur_time = time.strftime('%Y-%m-%d_%H:%M:%S', time.localtime(time.time()+8*3600))

        loss_final_str = '{:.4f}'.format(loss_final.item())
        l = optimizer.param_groups[0]['lr']
        logger.info(f"time -> {cur_time} | Epoch -> {epoch} | image_num -> {data['A_paths']} | loss final -> {loss_final_str} | lr -> {l}")

        pbar.set_description(f"Loss: {loss_final.item():.4f}")
        pbar.update(1)
        optimizer.zero_grad()
        loss_final.backward()
        optimizer.step()

    pbar.close()


