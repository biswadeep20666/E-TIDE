"""Config, seeding, logging and checkpoint helpers."""

import logging
import os
import random
import sys
import time

import numpy as np
import torch
import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def save_config(cfg, path):
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logger(work_dir, prefix="train"):
    os.makedirs(work_dir, exist_ok=True)
    log_path = os.path.join(work_dir, f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    logger = logging.getLogger("etide")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s - %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger, log_path


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model, optimizer=None, scheduler=None, epoch=None, best_val=None, cfg=None):
    state = {"model": model.state_dict(), "epoch": epoch, "best_val": best_val, "config": cfg}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location)
