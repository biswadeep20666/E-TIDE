"""Polarity-separated event frame sequences stored as .npz clips.

Layout:
    {root}/train/*.npz, {root}/val/*.npz, {root}/test/*.npz
Each .npz holds `frames`: [T, 2, H, W] (ON / OFF channels), either
    occurrence maps : uint8 in {0, 1}, 1 if at least one event fired in the bin (Eq. 1)
    event histograms: float32 in [0, 1], normalised per-pixel event counts

train / val: every sliding window of length T_in + T_out inside each clip.
test       : the first window of each clip (clips shorter than the window are skipped).
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPRESENTATIONS = ("occurrence", "histogram")


class EventFrameDataset(Dataset):
    """Returns (X, Y): X [T_in, 2, H, W], Y [T_out, 2, H, W], float32."""

    def __init__(self, root, split, t_in=10, t_out=10, height=128, width=128):
        self.folder = os.path.join(root, split)
        self.split = split
        self.t_in = t_in
        self.t_out = t_out
        self.window = t_in + t_out
        self.height = height
        self.width = width

        if not os.path.isdir(self.folder):
            raise FileNotFoundError(f"Split folder not found: {self.folder}")
        self.paths = sorted(os.path.join(self.folder, f) for f in os.listdir(self.folder)
                            if f.lower().endswith(".npz"))
        if not self.paths:
            raise RuntimeError(f"No .npz files found in {self.folder}")

        windows = []
        for p in self.paths:
            with np.load(p) as data:
                t = int(data["T"]) if "T" in data else int(data["frames"].shape[0])
            if split == "test":
                windows.append(1 if t >= self.window else 0)
            else:
                windows.append(max(0, t - self.window + 1))
        self.cum = np.cumsum([0] + windows)

    def __len__(self):
        return int(self.cum[-1])

    def __getitem__(self, idx):
        fid = int(np.searchsorted(self.cum, idx, side="right") - 1)
        offset = int(idx - self.cum[fid])
        with np.load(self.paths[fid]) as data:
            frames = data["frames"]  # [T, 2, H, W]

        if frames.shape[1] != 2:
            raise ValueError(f"Expected 2 polarity channels, got {frames.shape[1]}")
        if frames.shape[2:] != (self.height, self.width):
            raise ValueError(f"Clip HxW {frames.shape[2:]} != config {self.height}x{self.width}")

        end = offset + self.window
        if end > frames.shape[0]:  # repeat the last frame if the clip is short
            pad = np.repeat(frames[-1:], end - frames.shape[0], axis=0)
            frames = np.concatenate([frames, pad], axis=0)

        window = torch.from_numpy(frames[offset:end].astype(np.float32))
        return window[:self.t_in], window[self.t_in:]


def resolve_data(data_cfg, representation=None, root=None, from_roots=True):
    """Fill data_cfg['representation'] and data_cfg['root'].

    The root is `root` if given, else data_cfg['roots'][representation] when `from_roots`,
    else the existing data_cfg['root'].
    """
    rep = str(representation or data_cfg.get("representation", "occurrence")).lower()
    if rep not in REPRESENTATIONS:
        raise ValueError(f"Unknown data representation '{rep}', expected one of {REPRESENTATIONS}")
    data_cfg["representation"] = rep
    if root:
        data_cfg["root"] = root
    elif from_roots and "roots" in data_cfg:
        data_cfg["root"] = data_cfg["roots"][rep]
    if not data_cfg.get("root"):
        raise ValueError("No data root: set data.roots.<representation> or pass --data-root")
    return data_cfg


def build_dataloader(cfg, split, batch_size=None, shuffle=None):
    d = cfg["data"]
    ds = EventFrameDataset(d["root"], split, int(d["t_in"]), int(d["t_out"]),
                           int(d["height"]), int(d["width"]))
    num_workers = int(d["num_workers"])
    return DataLoader(
        ds,
        batch_size=int(batch_size or cfg["train"]["batch_size"]),
        shuffle=(split == "train") if shuffle is None else shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        drop_last=False,
    )
