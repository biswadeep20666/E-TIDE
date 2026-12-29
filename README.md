<div align="center">

<a href="https://ieeexplore.ieee.org/abstract/document/11776467"><img src="assets/etide_banner_orbitron_v2.svg" alt="E-TIDE · Accepted at IROS 2026 · Pittsburgh" width="100%" /></a>

### Fast, Structure-Preserving Motion Forecasting from Event Sequences

**Biswadeep Sen**<sup>1,2</sup> · **Benoit R. Cottereau**<sup>2,3</sup> · **Nicolas Cuperlier**<sup>2,4</sup> · **Terence Sim**<sup>1,2</sup>

<sub><sup>1</sup>National University of Singapore · <sup>2</sup>IPAL, CNRS IRL 2955 · <sup>3</sup>CerCo, CNRS UMR 5549 · <sup>4</sup>ETIS, CY Cergy Paris Université</sub>

**[📄 Paper (IEEE)](https://ieeexplore.ieee.org/abstract/document/11776467)** &nbsp;|&nbsp;
**[📝 arXiv](https://arxiv.org/abs/2603.27757)** &nbsp;|&nbsp;
**[🎬 Video](#video-demo)** &nbsp;|&nbsp;
**[🚀 Get Started](#getting-started)**

<img src="assets/etide_forecast_loop.gif" alt="E-TIDE forecasting future events on eTraM: ground truth on the left, E-TIDE forecast on the right" width="100%" />

<sub><b>Left:</b> ground truth · <b>Right:</b> E-TIDE forecast of future events. Red = ON events, blue = OFF events.</sub>

</div>

---

## 📢 News

- **[2026-11]** 🚀 Full training & evaluation code released (see below)!
- **[2026-08]** 🎉 E-TIDE has been **accepted at IROS 2026**, the IEEE/RSJ International Conference on Intelligent Robots and Systems (Pittsburgh, USA)!
- **[2026-03]** 📄 Paper released on [arXiv](https://arxiv.org/abs/2603.27757).

**🎉 The full E-TIDE training and evaluation code is out, and it's more flexible than ever!**

- 🎛️ **8 loss functions:** polarity-aware focal, standard focal, BCE, Dice and soft IoU (on occurrence maps), plus MSE, L1 and L1 + SSIM, each paired with our temporal difference regularizer.
- 🧩 **2 event representations:** binary occurrence maps or normalised event histograms. Switch with a single flag.
- 📏 **2 model sizes:** the featherweight **0.43M** `normal` model, or the **44.7M** `large` model when you want more capacity.
- 🎯 **Activity-masked gating:** point the channel gate at where the events actually are with `--gate-pooling activity`.
- ✨ **…and more:** one-command resume, saved predictions, and auto-named run folders so experiments never overwrite each other.

Mix and match in one line:

```bash
python train.py --config configs/etram_10to10.yaml --data histogram --size large --loss l1_ssim
```

👉 Jump to **[Getting Started](#getting-started)**.

## At a Glance

### ⚡ One pass. Zero diffusion.

E-TIDE forecasts **polarity-separated future event structure** with a fully parallel, deterministic network—without iterative sampling, recurrent updates, or large-scale pretraining.

- 🎯 **Motion structure that survives the forecast:** preserves thin boundaries, object contours, and temporally coherent event traces.
- 🚀 **Useful beyond prediction:** forecasted events achieve the strongest downstream segmentation and tracking results in our evaluation.
- 🤖 **Built for latency-critical robotics:** delivers predictable single-pass inference under tight compute and memory budgets.

| ⚡ **Inference Time** | 🧠 **Parameters** | 💾 **VRAM Usage** |
|:---:|:---:|:---:|
| **3.1 ms** | **0.4M** | **0.12 GB** |

## Qualitative Forecasting

<p align="center">
  <img src="https://github.com/user-attachments/assets/c8b1e872-7328-4952-80a4-8d028699e9c5" alt="Qualitative comparison of E-TIDE against E-Motion across multiple forecasting horizons" width="100%" />
</p>

<p align="center">
  <sub><b>Future event prediction across multiple horizons.</b> Given past event frames, E-TIDE preserves object boundaries and motion structure at <i>t+1</i>, <i>t+5</i>, and <i>t+10</i>.</sub>
</p>

## Downstream Perception

<p align="center">
  <img src="https://github.com/user-attachments/assets/1bbefeef-618c-4389-bdc2-812502207009" alt="Downstream perception results using E-TIDE forecasts" width="100%" />
</p>

<p align="center">
  <sub><b>Forecasts that remain useful beyond pixel-level reconstruction.</b> E-TIDE preserves task-relevant structure for downstream event-based perception.</sub>
</p>

## Video Demo

https://github.com/user-attachments/assets/af13cbe7-ce6c-462a-8be7-2e9e8df6d417

<p align="center">
  <sub>Qualitative rollout of future event representations predicted by E-TIDE.</sub>
</p>

## Getting Started

```bash
git clone https://github.com/biswadeep20666/E-TIDE.git && cd E-TIDE
pip install -r requirements.txt                      # PyTorch >= 2.0, numpy, pyyaml, tqdm

# Put the eTraM .npz clips (train/ val/ test/) under data/, e.g.
mkdir -p data && ln -s /path/to/etram_npz_10_10_binary_30hz_crop512_with_BG data/
python prepare_etram.py --data occurrence --src /path/to/ETram   # or build them from raw eTraM

python train.py --config configs/etram_10to10.yaml   # 10 -> 10 forecasting on eTraM
python test.py --ckpt work_dirs/etram_10to10_occurrence_normal_plfl_global/checkpoints/best.pth
```

See **[GETTING_STARTED.md](GETTING_STARTED.md)** for the data format, the occurrence and histogram representations, model sizes, loss options, resuming and saving predictions.

## Pretrained Models

Trained on the **eTraM** dataset.

| 🪶 **E-TIDE Normal** · Occurrence Maps | 🌊 **E-TIDE Large** · Event Histograms |
|:---:|:---:|
| **[⬇️ Download](https://github.com/biswadeep20666/E-TIDE/releases/download/v1.0/etide_etram_occurrence_normal.pth)** | **[⬇️ Download](https://github.com/biswadeep20666/E-TIDE/releases/download/v1.0/etide_etram_histogram_large.pth)** |

## Release Status

- [x] Training and evaluation code
- [x] Pretrained checkpoints
- [x] Data preparation script

## Acknowledgements

Parts of our code implementation were inspired by [OpenSTL](https://github.com/chengtan9907/OpenSTL), an open-source toolbox for spatiotemporal predictive learning. Go check out the great work they are doing! 🙌

## Citation

If you find E-TIDE useful in your research, please cite our paper:

```bibtex
@inproceedings{sen2026etide,
  title     = {E-TIDE: Fast, Structure-Preserving Motion Forecasting from Event Sequences},
  author    = {Sen, Biswadeep and Cottereau, Benoit R. and Cuperlier, Nicolas and Sim, Terence},
  booktitle = {2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  address   = {Pittsburgh, PA, USA},
  pages     = {4999--5006},
  year      = {2026},
  doi       = {10.1109/IROS61738.2026.11776467}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE).
Copyright © 2026 Biswadeep Sen, Benoit R. Cottereau, Nicolas Cuperlier and Terence Sim.
