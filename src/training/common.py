from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class LossBundle:
    loss_type: str
    criterion: Optional[nn.Module]
    focal_alpha: float
    focal_gamma: float
    pos_weight_value: float


@dataclass
class SchedulerBundle:
    """调度器配置与实例的打包结果。"""
    name: str
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler]


def set_random_seed(seed: int, include_torch: bool = True) -> None:
    """统一设置随机种子，保证实验尽量可复现。"""
    import random

    random.seed(seed)
    np.random.seed(seed)
    if include_torch:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def resolve_device(training_cfg: Dict[str, Any], logger=None) -> torch.device:
    """根据训练配置解析运行设备，并处理 cuda 不可用时的回退逻辑。"""
    device_name = training_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        if logger is not None:
            logger.info("[device] cuda requested but unavailable, fallback to cpu")
        device_name = "cpu"
    device = torch.device(device_name)
    if logger is not None:
        logger.info("[device] using device=%s", device)
    return device


def time_based_split_indices(time_values: np.ndarray, test_size: float) -> Tuple[np.ndarray, np.ndarray]:
    """按时间顺序切分索引，用于构造 train/eval 时间划分。"""
    sorted_idx = np.argsort(time_values)
    split_pos = int(len(sorted_idx) * (1.0 - float(test_size)))
    return sorted_idx[:split_pos], sorted_idx[split_pos:]


def build_loss_bundle(
    loss_cfg: Dict[str, Any],
    positive_rate: float,
    device: torch.device,
) -> LossBundle:
    """根据配置构建损失函数、focal 参数与正样本权重信息。"""
    loss_type = str(loss_cfg.get("name", "bce")).lower()
    use_pos_weight = bool(loss_cfg.get("use_pos_weight", False))
    focal_alpha = float(loss_cfg.get("focal_alpha", 0.25))
    focal_gamma = float(loss_cfg.get("focal_gamma", 2.0))
    criterion: Optional[nn.Module] = None
    pos_weight_value = 1.0
    if loss_type == "bce":
        if use_pos_weight:
            pos_weight_value = max((1.0 - positive_rate) / max(positive_rate, 1e-8), 1e-6)
            pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()
    return LossBundle(
        loss_type=loss_type,
        criterion=criterion,
        focal_alpha=focal_alpha,
        focal_gamma=focal_gamma,
        pos_weight_value=pos_weight_value,
    )


def build_scheduler_bundle(
    optimizer: torch.optim.Optimizer,
    training_cfg: Dict[str, Any],
    train_loader_len: int,
) -> SchedulerBundle:
    """根据配置构建学习率调度器，目前支持带 warmup 的 cosine 调度。"""
    import math

    scheduler_name = str(training_cfg.get("scheduler", "none")).lower()
    warmup_ratio = float(training_cfg.get("warmup_ratio", 0.05))
    total_steps = int(training_cfg.get("max_epochs", 10)) * max(1, train_loader_len)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = None
    if scheduler_name == "cosine":
        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    return SchedulerBundle(name=scheduler_name, scheduler=scheduler)
