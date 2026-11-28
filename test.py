#!/usr/bin/env python3
"""Evaluate an E-TIDE checkpoint on the test split.

    python test.py --ckpt work_dirs/etram_10to10_occurrence_normal_plfl_global/checkpoints/best.pth
    python test.py --ckpt ... --save-preds      # also writes inputs / trues / preds to .npz
"""

import argparse
import os

import numpy as np
import torch

from etide.data import REPRESENTATIONS, build_dataloader, resolve_data
from etide.engine import evaluate
from etide.losses import build_loss
from etide.model import build_model
from etide.utils import load_checkpoint, load_config, setup_logger


def parse_args():
    p = argparse.ArgumentParser(description="Test E-TIDE")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", help="defaults to the config stored in the checkpoint")
    p.add_argument("--data", choices=REPRESENTATIONS,
                   help="override data.representation (defaults to the one the checkpoint used)")
    p.add_argument("--data-root", help="override the dataset folder")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--save-preds", action="store_true")
    p.add_argument("--out-dir", help="defaults to <work_dir>/saved")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.ckpt, map_location=device)

    if args.config:
        cfg = load_config(args.config)
    elif ckpt.get("config"):
        cfg = ckpt["config"]
    else:
        raise ValueError("Checkpoint has no stored config; pass --config.")
    # keep the checkpoint's dataset folder unless the representation or root is overridden
    resolve_data(cfg["data"], args.data, args.data_root,
                 from_roots=bool(args.data) or not cfg["data"].get("root"))
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers

    rep = cfg["data"]["representation"]
    work_dir = cfg["train"]["work_dir"].format(data=rep, size=cfg["model"].get("size", "normal"),
                                               loss=cfg["loss"].get("type", "plfl"),
                                               pooling=cfg["model"].get("gate_pooling", "global"))
    out_dir = args.out_dir or os.path.join(work_dir, "saved")
    logger, _ = setup_logger(os.path.dirname(out_dir.rstrip("/")) or ".", "test")

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    criterion = build_loss(cfg).to(device)
    loader = build_dataloader(cfg, args.split, batch_size=args.batch_size, shuffle=False)
    logger.info(f"Checkpoint {args.ckpt} (epoch {ckpt.get('epoch')}) | {args.split}: "
                f"{len(loader.dataset)} windows | data: {rep} ({cfg['data']['root']})")

    result = evaluate(model, loader, criterion, device, desc=args.split,
                      return_outputs=args.save_preds)
    metrics, outputs = result if args.save_preds else (result, None)
    logger.info(f"Size: {cfg['model'].get('size', 'normal')} | "
                f"Loss: {criterion.name} + {criterion.ddr_weight} * DDR | "
                f"gate pooling: {cfg['model'].get('gate_pooling', 'global')}")
    logger.info(f"{args.split}: loss {metrics['loss']:.7f} | {criterion.name} {metrics['base']:.7f} | "
                f"DDR {metrics['ddr']:.7f} | MSE {metrics['mse']:.7f}")

    if outputs is not None:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{args.split}_predictions.npz")
        np.savez(path, **{k: v.numpy() for k, v in outputs.items()})
        logger.info(f"Saved inputs, trues ({outputs['trues'].dtype}) and preds (float16) to {path}")


if __name__ == "__main__":
    main()
