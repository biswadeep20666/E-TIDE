#!/usr/bin/env python3
"""Build the eTraM .npz clips for train.py / test.py from the raw recordings.

    python prepare_etram.py --data occurrence --src /path/to/ETram
    python prepare_etram.py --data histogram --src /path/to/ETram

--src needs train/ val/ test/ folders holding the *_td.h5 recordings and their *_bbox.npy boxes.

Events are binned at 30 Hz, center-cropped to 512x512 and downsampled to 128x128. Each saved clip is a
run of consecutive 10 -> 10 windows in which objects stay visible and no new object enters during the
future frames. The boxes only select the clips: background events are kept.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from etide.data import REPRESENTATIONS
from etide.utils import load_config

SPLITS = ("train", "val", "test")
FPS = 30
CROP = 512              # side of the center crop, in sensor pixels
SIZE = 128              # side of the output frames
T_IN, T_OUT = 10, 10
MIN_PRESENCE = 0.9      # fraction of frames in a window that must contain an object
MASK_GROW = 2           # pixels added around each box in obj_mask


def parse_args():
    p = argparse.ArgumentParser(description="Prepare eTraM for E-TIDE")
    p.add_argument("--src", required=True, help="raw eTraM folder with train/ val/ test/")
    p.add_argument("--data", choices=REPRESENTATIONS, default="occurrence")
    p.add_argument("--out", help="output folder (defaults to data.roots.<data> in the config)")
    p.add_argument("--config", default="configs/etram_10to10.yaml")
    return p.parse_args()


def frame_edges(t_min, t_max):
    """Integer microsecond edges of consecutive 1/FPS s bins that fit in [t_min, t_max]."""
    n = (t_max - t_min) * FPS // 1_000_000 + 2
    edges = t_min + np.arange(n, dtype=np.int64) * 1_000_000 // FPS
    return edges[edges <= t_max]


def off_events(p):
    """Mask of the OFF events, encoded as 0, -1 or 255."""
    return p == 255 if p.max() == 255 else p <= 0


def count_events(events, times, edges, x0, y0, side):
    """Per-pixel event counts [T, 2, SIZE, SIZE], channel 0 = ON, channel 1 = OFF."""
    idx = np.searchsorted(times, edges)
    counts = np.zeros((len(edges) - 1, 2, SIZE, SIZE), np.int32)
    for i, (a, b) in enumerate(zip(idx[:-1], idx[1:])):
        x = events["x"][a:b].astype(np.int64) - x0
        y = events["y"][a:b].astype(np.int64) - y0
        keep = (x >= 0) & (x < side) & (y >= 0) & (y < side)
        if not keep.any():
            continue
        x, y = x[keep] * SIZE // side, y[keep] * SIZE // side
        channel = off_events(events["p"][a:b][keep]).astype(np.int64)
        flat = (channel * SIZE + y) * SIZE + x
        counts[i] = np.bincount(flat, minlength=2 * SIZE * SIZE).reshape(2, SIZE, SIZE)
    return counts


def load_boxes(path, times, width, height):
    """Box times (in the event clock's microseconds), corners [N, 4] in sensor pixels and track ids."""
    boxes = np.load(path)
    t = boxes["t"].astype(np.float64)
    span = float(t.max() - t.min()) if t.size else 0.0
    if span > 0:  # box times may be stored in us, ms or s
        t *= min((1.0, 1e3, 1e6), key=lambda k: abs(span * k / max(1, times[-1] - times[0]) - 1))
    x, y, w, h = (boxes[k].astype(np.float32) for k in "xywh")
    corners = np.stack([np.clip(x, 0, width - 1), np.clip(y, 0, height - 1),
                        np.clip(x + w, 0, width), np.clip(y + h, 0, height)], axis=1)
    return t.astype(np.int64), corners, boxes["track_id"].astype(np.int64)


def objects_per_frame(boxes, edges, x0, y0, side):
    """Track ids visible in the crop at each frame, and the box masks [T, SIZE, SIZE]."""
    t, corners, track_ids = boxes
    n = len(edges) - 1
    ids = [set() for _ in range(n)]
    masks = np.zeros((n, SIZE, SIZE), np.uint8)
    frame = np.searchsorted(edges[1:], t, side="right") - 1  # last frame completed at the box time
    c = np.clip(corners - np.float32([x0, y0, x0, y0]), 0, side)
    visible = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1]) >= 1
    lo = np.maximum(np.floor(c[:, :2] * SIZE / side).astype(int) - MASK_GROW, 0)
    hi = np.ceil(c[:, 2:] * SIZE / side).astype(int) + MASK_GROW
    for i in np.flatnonzero(visible & (frame >= 0)):
        ids[frame[i]].add(int(track_ids[i]))
        masks[frame[i], lo[i, 1]:hi[i, 1], lo[i, 0]:hi[i, 0]] = 1
    return ids, masks


def find_runs(ids):
    """[start, end) frame ranges covered by consecutive valid windows."""
    window = T_IN + T_OUT
    runs = []
    for s in range(len(ids) - window + 1):
        if sum(bool(f) for f in ids[s:s + window]) < np.ceil(MIN_PRESENCE * window):
            continue
        past = set().union(*ids[s:s + T_IN])
        future = set().union(*ids[s + T_IN:s + window])
        if not future <= past:  # an object enters during the future frames
            continue
        if runs and s == runs[-1][1] - window + 1:
            runs[-1][1] += 1
        else:
            runs.append([s, s + window])
    return runs


def process_recording(path, box_path, out_prefix, data):
    """Save the clips of one recording as <out_prefix>_1.npz, <out_prefix>_2.npz, ...; return their number."""
    with h5py.File(path, "r") as f:
        events = f["events"]
        height, width = int(events["height"][()]), int(events["width"][()])
        times = events["t"][:]
        if times.size == 0:
            return 0
        edges = frame_edges(int(times[0]), int(times[-1]))
        side = min(CROP, width, height)
        x0, y0 = (width - side) // 2, (height - side) // 2
        ids, masks = objects_per_frame(load_boxes(box_path, times, width, height), edges, x0, y0, side)
        runs = find_runs(ids)
        if not runs:
            return 0
        counts = count_events(events, times, edges, x0, y0, side)

    for k, (a, b) in enumerate(runs, start=1):
        clip = counts[a:b]
        if data == "histogram":
            scale = np.float32(max(1, clip.max()))
            frames, extra = clip.astype(np.float32) / scale, {"normalization_constant": scale}
        else:
            frames, extra = (clip > 0).astype(np.uint8), {"min_count": np.int32(0)}
        np.savez_compressed(
            f"{out_prefix}_{k}.npz", frames=frames,
            H=np.int16(SIZE), W=np.int16(SIZE), T=np.int16(b - a),
            crop_x0=np.int32(x0), crop_y0=np.int32(y0), crop_side=np.int32(side),
            sensor_H=np.int32(height), sensor_W=np.int32(width),
            time_unit=np.bytes_("us"), frame_freq_hz=np.int32(FPS),
            time_min=edges[a], time_max=edges[b], bin_start_us=edges[a:b], bin_end_us=edges[a + 1:b + 1],
            present_mask=np.array([bool(f) for f in ids[a:b]], np.uint8), obj_mask=masks[a:b],
            valid_seq_hist=np.int32(T_IN), valid_seq_pred=np.int32(T_OUT),
            source=str(path), run_start_idx=np.int32(a), run_end_idx=np.int32(b), **extra)
    return len(runs)


def main():
    args = parse_args()
    src = Path(args.src)
    out = Path(args.out or load_config(args.config)["data"]["roots"][args.data])
    recordings = {s: sorted((src / s).rglob("*.h5")) for s in SPLITS}
    if not any(recordings.values()):
        raise SystemExit(f"No .h5 recordings found in {src}/train, {src}/val or {src}/test")
    if any(out.glob("*/*.npz")):
        raise SystemExit(f"{out} already contains clips; choose another folder with --out")

    for split, paths in recordings.items():
        (out / split).mkdir(parents=True, exist_ok=True)
        clips = 0
        for path in tqdm(paths, desc=split):
            name = path.stem[:-3] if path.stem.endswith("_td") else path.stem
            box_path = path.with_name(f"{name}_bbox.npy")
            if not box_path.exists():
                tqdm.write(f"Skipping {path.name}: {box_path.name} not found")
                continue
            clips += process_recording(path, box_path, out / split / name, args.data)
        print(f"{split}: {clips} clips from {len(paths)} recordings")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
