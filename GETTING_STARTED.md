# Getting started with E-TIDE

E-TIDE is a lightweight model that forecasts future event-camera activity. Given `T_in` past
polarity-separated event frames, it predicts the next `T_out` frames in a single deterministic
forward pass. It uses no recurrence, no diffusion sampling and no pretraining.

```
X [B, T_in, 2, H, W]
  -> Encoder (shared over time)          e_t  [C_s, H', W']
  -> pack time into channels             Z    [B, D = T_in * C_s, H', W']
  -> TIDE interaction core (N_T blocks)  Z+   [B, D, H', W']
  -> unpack + Decoder                    S    [B, T_out, 2, H, W]
```

Two event-frame representations are supported (`data.representation`, `--data`):

| Representation | Frame values | Network output `S` | Prediction `Y_hat` |
|---|---|---|---|
| `occurrence` (default) | binary {0, 1}: at least one event of that polarity fired in the bin | logits | `sigmoid(S)` |
| `histogram` | normalised event counts in [0, 1] | direct regression | `S` |

Each **TIDE block** (Temporal Interaction for Dynamic Events) combines:
- **static mixing**: a large-kernel depthwise conv (`k1`), a dilated depthwise conv (`k2`, dilation `rho`) and a pointwise projection;
- **dynamic gating**: a channel gate `g = sigmoid(W2 relu(W1 Pool(U)))` (reduction `r`). `Pool` is either
  global average pooling or **activity-masked pooling**, which averages only over the locations whose activity
  `m = mean_j |U_j|` is at or above its `q`-quantile;
- a **multiplicative interaction** of the two paths, inside a pre-norm residual block with an FFN, layer scale and stochastic depth.

Training minimises a base loss plus a **temporal difference regularizer** (DDR) weighted by `alpha_DDR`.
The base loss is one of:

| `loss.type` | Base loss | Applied to | Data |
|---|---|---|---|
| `plfl` (default) | polarity-aware focal loss with separate ON/OFF weights `(lambda_+, lambda_-)` | logits `S` | occurrence only |
| `focal` | standard sigmoid focal loss (`alpha`, `gamma`), both polarities weighted alike | logits `S` | occurrence only |
| `bce` | binary cross-entropy; `loss.bce_pos_weight` > 1 up-weights the rare event pixels | logits `S` | occurrence only |
| `dice` | soft Dice loss, per sample | `Y_hat` | occurrence only |
| `iou` | soft IoU (Jaccard) loss, per sample | `Y_hat` | occurrence only |
| `mse` | mean squared error | `Y_hat` | both |
| `l1` | mean absolute error | `Y_hat` | both |
| `l1_ssim` | `(1 - w) * L1 + w * clamp((1 - SSIM) / 2, 0, 1)`, `w = ssim_weight` (0.5); 11x11 Gaussian SSIM (sigma 1.5, zero padding) per frame and polarity | `Y_hat` | both |

DDR is always computed on the network output `S`. With equal polarity weights `(0.5, 0.5)`, `plfl`
equals `focal`; they differ once `loss.polarity_weights` is set otherwise.

Two model sizes are available:

| `model.size` | `C_s` | Encoder / decoder layers (`H'`) | Core width | `N_T` | Parameters |
|---|---|---|---|---|---|
| `normal` (default) | 8 | 2 (`H/2`) | 64 | 4 | 0.43M |
| `large` | 64 | 4 (`H/4`) | 512 | 8 | 44.7M |

## Repository layout

```
configs/etram_10to10.yaml            eTraM 10 -> 10 configuration
etide/model.py                       ETIDE, EventEncoder, TIDEInteractionCore, TIDEBlock, TIDE,
                                     StaticMixing, DynamicGating, EventDecoder
etide/losses.py                      PolarityAwareFocalLoss, FocalLoss, BCELoss, SoftDiceLoss, SoftIoULoss,
                                     L1SSIMLoss, DifferenceDivergenceRegularizer, ETIDELoss
etide/data.py                        EventFrameDataset (sliding windows over .npz clips)
etide/engine.py                      train / evaluation loops
train.py                             training entry point
test.py                              evaluation + optional prediction dump
```

## Installation

```bash
pip install -r requirements.txt   # PyTorch >= 2.0 (CUDA build recommended), numpy, pyyaml, tqdm
```

## Data

Each split is a folder of `.npz` clips:

```
<root>/train/*.npz   <root>/val/*.npz   <root>/test/*.npz
```

Every clip stores `frames` of shape `[T, 2, H, W]` (ON and OFF channels):
- **occurrence maps**: `uint8` in {0, 1}; a pixel is 1 if at least one event of that polarity fired in the time bin.
- **event histograms**: `float32` in [0, 1]; normalised per-pixel event counts.

For eTraM we use 30 Hz bins and 512x512 crops with non-trivial activity, downsampled to 128x128.
The two eTraM datasets contain the same clips and differ only in this encoding.

- **train / val**: every sliding window of `T_in + T_out` frames in each clip.
- **test**: the first window of each clip.

The folder for each representation is set in `data.roots`; `--data-root` overrides it. By default the
datasets are expected under `data/`:

```bash
mkdir -p data
ln -s /path/to/etram_npz_10_10_binary_30hz_crop512_with_BG data/                  # occurrence
ln -s /path/to/etram_10_10_128x128_normalized_hists_30hz_crop512_with_BG data/   # histogram
```

## Training

```bash
python train.py --config configs/etram_10to10.yaml                          # occurrence, plfl, global pooling
python train.py --config configs/etram_10to10.yaml --loss l1_ssim --gate-pooling activity
python train.py --config configs/etram_10to10.yaml --data histogram --loss l1_ssim
python train.py --config configs/etram_10to10.yaml --data histogram --size large --loss l1_ssim
```

| Flag | Config key | Choices |
|---|---|---|
| `--data` | `data.representation` | `occurrence` (default), `histogram` |
| `--size` | `model.size` | `normal` (default), `large` |
| `--loss` | `loss.type` | occurrence only: `plfl` (default), `focal`, `bce`, `dice`, `iou`; both: `mse`, `l1`, `l1_ssim` |
| `--gate-pooling` | `model.gate_pooling` | `global` (default), `activity` (quantile `model.activity_quantile`) |

Outputs go to `train.work_dir`, which defaults to `work_dirs/etram_10to10_{data}_{size}_{loss}_{pooling}/`
(for example `work_dirs/etram_10to10_occurrence_normal_plfl_global/`), so runs with different flags never
overwrite each other:
- `config.yaml`: the resolved config.
- `train_<timestamp>.log`: model summary and per-epoch losses.
- `checkpoints/last.pth`: written after every epoch.
- `checkpoints/best.pth`: the epoch with the lowest validation base loss (the selected loss without DDR).

Every epoch also logs the validation MSE of `Y_hat`, so runs trained with different losses can be compared.

To resume an interrupted run (restores model, optimizer, LR schedule and epoch; the data, size, loss
and pooling must match the checkpoint):

```bash
python train.py --config configs/etram_10to10.yaml \
    --resume work_dirs/etram_10to10_occurrence_normal_plfl_global/checkpoints/last.pth
```

Other overrides: `--data-root`, `--work-dir`, `--epochs`, `--num-workers` and `--device cuda:1`.

## Testing

```bash
python test.py --ckpt work_dirs/etram_10to10_occurrence_normal_plfl_global/checkpoints/best.pth               # loss + MSE on test
python test.py --ckpt work_dirs/etram_10to10_occurrence_normal_plfl_global/checkpoints/best.pth --save-preds  # + <work_dir>/saved/test_predictions.npz
```

The data representation, dataset folder, model size, loss type and gate pooling are read from the config
stored in the checkpoint (`--data` / `--data-root` override the dataset).

The saved `.npz` holds `inputs`, `trues` and `preds = Y_hat`, each `[N, T, 2, H, W]`. Inputs and targets are
`uint8` for occurrence maps and `float16` for histograms; predictions are `float16`.

## Configuration and paper notation

| Paper | Config key | eTraM value |
|---|---|---|
| `T_in -> T_out` | `data.t_in`, `data.t_out` | 10 -> 10 |
| event frames | `data.representation` | `occurrence` |
| `C_s` (so `D = T_in * C_s`), `N_T` | set by `model.size` | `normal`: 8 (D = 80), 4 |
| `(k1, k2)`, `rho` | `model.k1`, `model.k2`, `model.dilation` | (5, 7), 3 |
| `r` (gate reduction) | `model.gate_reduction` | 16 |
| gate pooling, `q` | `model.gate_pooling`, `model.activity_quantile` | `global`, 0.98 |
| `e` (FFN expansion) | `model.ffn_ratio` | 8 |
| DropPath | `model.drop_path` | 0.2 |
| base loss | `loss.type` | `plfl` |
| `alpha`, `gamma` (focal) | `loss.focal_alpha`, `loss.focal_gamma` | 0.75, 2.0 |
| `(lambda_+, lambda_-)` | `loss.polarity_weights` | (0.5, 0.5) |
| BCE positive weight (`bce`) | `loss.bce_pos_weight` | 1.0 |
| SSIM weight `w`, window (`l1_ssim`) | `loss.ssim_weight`, `loss.ssim_window` | 0.5, 11 |
| `alpha_DDR`, `tau` | `loss.ddr_weight`, `loss.ddr_tau` | 0.1, 0.1 |

Optimisation uses Adam (lr 1e-3, no weight decay) with a one-cycle LR schedule stepped every
iteration, batch size 4, 20 epochs and seed 42.
