#!/usr/bin/env python3
"""Train E-TIDE.

    python train.py --config configs/etram_10to10.yaml
    python train.py --config configs/etram_10to10.yaml --data histogram --loss l1_ssim
    python train.py --config configs/etram_10to10.yaml --size large --loss l1_ssim --gate-pooling activity
    python train.py --config configs/etram_10to10.yaml \
        --resume work_dirs/etram_10to10_occurrence_normal_plfl_global/checkpoints/last.pth
"""

import argparse
import math
import os
import platform

import torch

from etide.data import REPRESENTATIONS, build_dataloader, resolve_data
from etide.engine import evaluate, train_one_epoch
from etide.losses import BINARY_ONLY_LOSSES, LOSS_TYPES, build_loss
from etide.model import GATE_POOLING, MODEL_SIZES, build_model, resolve_model_size
from etide.utils import (count_parameters, load_checkpoint, load_config, save_checkpoint,
                         save_config, seed_everything, setup_logger)


def parse_args():
    p = argparse.ArgumentParser(description="Train E-TIDE")
    p.add_argument("--config", default="configs/etram_10to10.yaml")
    p.add_argument("--data", choices=REPRESENTATIONS, help="override data.representation")
    p.add_argument("--size", choices=tuple(MODEL_SIZES), help="override model.size")
    p.add_argument("--loss", choices=LOSS_TYPES, help="override loss.type")
    p.add_argument("--gate-pooling", choices=GATE_POOLING, help="override model.gate_pooling")
    p.add_argument("--data-root", help="override the dataset folder for the selected representation")
    p.add_argument("--work-dir", help="override train.work_dir")
    p.add_argument("--epochs", type=int, help="override train.epochs")
    p.add_argument("--num-workers", type=int, help="override data.num_workers")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--resume", help="checkpoint (.pth) written by this script to resume from")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.size:
        cfg["model"]["size"] = args.size
    size, arch = resolve_model_size(cfg["model"])
    cfg["model"]["size"] = size
    cfg["model"].update(arch)  # store the resolved architecture in the saved config
    if args.loss:
        cfg["loss"]["type"] = args.loss
    if args.gate_pooling:
        cfg["model"]["gate_pooling"] = args.gate_pooling
    cfg["loss"]["type"] = str(cfg["loss"].get("type", "plfl")).lower()
    cfg["model"]["gate_pooling"] = str(cfg["model"].get("gate_pooling", "global")).lower()
    resolve_data(cfg["data"], args.data, args.data_root)
    rep = cfg["data"]["representation"]
    if cfg["loss"]["type"] in BINARY_ONLY_LOSSES and rep != "occurrence":
        raise ValueError(f"loss.type={cfg['loss']['type']} needs binary occurrence maps; use "
                         "--loss mse, l1 or l1_ssim with --data histogram")
    if args.work_dir:
        cfg["train"]["work_dir"] = args.work_dir
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers

    tc = cfg["train"]
    if int(cfg["data"]["t_in"]) != int(cfg["data"]["t_out"]):
        raise ValueError("E-TIDE predicts T_out = T_in frames in one pass; set t_out == t_in.")
    if str(tc.get("optimizer", "adam")).lower() != "adam" or \
            str(tc.get("scheduler", "onecycle")).lower() != "onecycle":
        raise ValueError("Only optimizer=adam with scheduler=onecycle is supported.")

    tc["work_dir"] = tc["work_dir"].format(data=rep, size=size, loss=cfg["loss"]["type"],
                                           pooling=cfg["model"]["gate_pooling"])
    work_dir = tc["work_dir"]
    ckpt_dir = os.path.join(work_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    logger, log_path = setup_logger(work_dir, "train")
    save_config(cfg, os.path.join(work_dir, "config.yaml"))

    seed_everything(int(tc["seed"]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    logger.info(f"Python {platform.python_version()} | torch {torch.__version__} | device {device}"
                + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    logger.info(f"Config: {args.config}\n{cfg}")

    train_loader = build_dataloader(cfg, "train")
    val_loader = build_dataloader(cfg, "val", shuffle=False)
    logger.info(f"Data: {rep} ({cfg['data']['root']}) | train windows: {len(train_loader.dataset)} "
                f"({len(train_loader)} steps/epoch) | val windows: {len(val_loader.dataset)}")

    model = build_model(cfg).to(device)
    criterion = build_loss(cfg).to(device)
    logger.info(f"Model:\n{model}")
    logger.info(f"Model size: {size} {arch} | trainable parameters: "
                f"{count_parameters(model) / 1e6:.3f}M")
    name = criterion.name
    logger.info(f"Loss: {name} + {criterion.ddr_weight} * DDR | "
                f"gate pooling: {cfg['model']['gate_pooling']}")

    epochs = int(tc["epochs"])
    lr = float(tc["lr"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(tc["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * len(train_loader),
        final_div_factor=float(tc["final_div_factor"]))

    start_epoch, best_val = 0, math.inf
    if args.resume:
        ckpt = load_checkpoint(args.resume, map_location=device)
        prev = ckpt.get("config") or {}
        for section, key, default in (("data", "representation", "occurrence"),
                                      ("model", "size", "normal"), ("loss", "type", "plfl"),
                                      ("model", "gate_pooling", "global")):
            old = str(prev.get(section, {}).get(key, default)).lower()
            if old != cfg[section][key]:
                raise ValueError(f"Cannot resume: checkpoint was trained with {section}.{key}={old}, "
                                 f"current run uses {cfg[section][key]}")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt["best_val"]) if ckpt.get("best_val") is not None else math.inf
        logger.info(f"Resumed from {args.resume} (next epoch {start_epoch}, best val {best_val:.7f})")

    for epoch in range(start_epoch, epochs):
        tr = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, epoch, logger)
        va = evaluate(model, val_loader, criterion, device, desc=f"val {epoch}")
        val_loss = va["base"]  # checkpoint selection on the validation base loss (without DDR)

        logger.info(
            f"Epoch {epoch}: Lr: {scheduler.get_last_lr()[0]:.7f} | "
            f"Train Loss: {tr['loss']:.7f} ({name} {tr['base']:.7f}, DDR {tr['ddr']:.7f}) | "
            f"Val {name}: {val_loss:.7f} | Val DDR: {va['ddr']:.7f}"
            + (f" | Val MSE: {va['mse']:.7f}" if criterion.loss_type != "mse" else ""))

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
        save_checkpoint(os.path.join(ckpt_dir, "last.pth"), model, optimizer, scheduler,
                        epoch, best_val, cfg)
        if is_best:
            save_checkpoint(os.path.join(ckpt_dir, "best.pth"), model, optimizer, scheduler,
                            epoch, best_val, cfg)
            logger.info(f"  new best (val {name} {best_val:.7f}) -> {ckpt_dir}/best.pth")

    logger.info(f"Done. Best val {name}: {best_val:.7f}. Log: {log_path}")


if __name__ == "__main__":
    main()
