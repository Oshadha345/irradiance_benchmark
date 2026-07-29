<div align="center">

# A Controlled Visual-Backbone Benchmark

### Multimodal Short-Term Solar Irradiance Forecasting

*A fixed forecasting scaffold for comparing CNN, Transformer, and visual state-space encoders.*

[![Accepted at MERCon 2026](https://img.shields.io/badge/Accepted-MERCon%202026-c96b20)](https://mercon.uom.lk/)
[![arXiv](https://img.shields.io/badge/arXiv-2607.23633-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.23633)
[![Project Page](https://img.shields.io/badge/Project-Website-0f7890)](https://oshadha345.github.io/irradiance_benchmark/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Weights](https://img.shields.io/badge/Weights-Hugging%20Face-f2c94c?logo=huggingface&logoColor=black)](https://huggingface.co/OoshadhaSam/solar-irradiance-visual-backbone-benchmark)
[![Checkpoint License](https://img.shields.io/badge/Weights-CC_BY--NC--SA_4.0-2f855a)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

**[Project page](https://oshadha345.github.io/irradiance_benchmark/)** · **[arXiv](https://arxiv.org/abs/2607.23633)** · **[PDF](https://arxiv.org/pdf/2607.23633)** · **[Model checkpoints](https://huggingface.co/OoshadhaSam/solar-irradiance-visual-backbone-benchmark)**

Oshadha Samarakoon · Dushan Herath · Ishara Ranmandala · Dilshara Herath<br>
Roshan Godaliyadda · Parakrama Ekanayake · Vijitha Herath

University of Peradeniya · Multidisciplinary AI Research Centre (MARC)

</div>

---

## Overview

Sky-image forecasting papers often change the image encoder, temporal model, fusion block, target, and training recipe at the same time. This repository takes a narrower approach: **keep the multimodal forecasting pipeline fixed and vary only the visual backbone family and scale**.

The benchmark evaluates ConvNeXt, Swin Transformer, VMamba, Spatial Mamba, and MambaVision under one controlled protocol for **10-minute-ahead global horizontal irradiance (GHI) forecasting** on Folsom and NREL.

### Highlights

- **Controlled comparison:** identical preprocessing, temporal context, fusion, regression head, optimization, seed, and chronological split policy.
- **Broad encoder coverage:** 18 CNN, Transformer, and visual state-space configurations.
- **Physical evaluation:** clear-sky-index predictions are transformed back to GHI and evaluated in W/m².
- **Operational baselines:** every result is compared with smart persistence and a temporal-only diagnostic.
- **Efficiency and interpretation:** parameters, FLOPs, FPS, and effective receptive field visualizations are reported together.

<div align="center">
  <img src="figures/paper/architecture.png" alt="Shared multimodal solar irradiance forecasting architecture" width="100%">
  <br>
  <sub>Only the four-stage visual backbone family and scale change between experiments.</sub>
</div>

---

## Benchmark Contract

| Axis | Fixed setting |
|---|---|
| Input processing | 224 × 224 resize, circular sky-dome mask, ImageNet normalization |
| Forecast target | 10-minute-ahead clear-sky index, transformed back to physical GHI units |
| Weather context | 40 timesteps × 7 channels |
| Visual interface | Four stages, 256-D projection per stage, 1024-D visual descriptor |
| Temporal pathway | Single-layer LSTM, 128-D descriptor |
| Fusion and head | Concatenation, LayerNorm, 256-unit GELU, dropout 0.3, linear output |
| Optimization | Huber loss, AdamW, batch size 32, 8 epochs, seed 42, cosine schedule |
| Evaluation | Chronological splits, RMSE, nRMSE, MAE, MBE, R², FS, parameters, FLOPs, FPS, ERF |
| Varied factor | Visual backbone family and scale only |

The evaluated visual configurations are ConvNeXt T/S/B/L, Swin T/S/B, VMamba T/S/B, Spatial Mamba T/S/B, and MambaVision T/T2/S/B/L.

## Headline Results

Lower RMSE is better. Forecast skill (FS) is measured relative to clear-sky-index smart persistence.

### Folsom strict split

| Model | RMSE (W/m²) | FS (%) | Interpretation |
|---|---:|---:|---|
| Smart persistence | 81.37 | 0.00 | Operational reference |
| Temporal-only | 69.51 | 14.57 | Weather-history diagnostic |
| **VMamba Small** | **65.39** | **19.64** | Best visual RMSE |
| Swin Base | 65.50 | 19.50 | Closely matched runner-up |
| Spatial Mamba Small | 65.99 | 18.89 | Third visual model |

### NREL strict low-data split

| Model | RMSE (W/m²) | FS (%) | Interpretation |
|---|---:|---:|---|
| **Smart persistence** | **17.48** | **0.00** | Best overall |
| Temporal-only | 21.33 | −22.00 | Best learned diagnostic |
| Swin Tiny | 23.76 | −35.94 | Best visual model |
| ConvNeXt Tiny | 27.09 | −54.96 | Second visual model |
| MambaVision Large | 28.91 | −65.35 | Third visual model |

> NREL contains only 313 matched strict-test samples. It is reported as a low-data stress test, not as a statistically resolved site-level backbone ranking. See the [project page](https://oshadha345.github.io/irradiance_benchmark/#results) for the complete interactive result table and accuracy-throughput plot.

---

## Effective Receptive Fields

The ERF overlays use the same forecasting head and expose how representative encoders distribute sensitivity over the sky dome.

<table>
  <tr>
    <td align="center"><img src="figures/paper/erf/convnext_tiny.png" alt="ConvNeXt Tiny ERF" width="100%"><br><b>ConvNeXt Tiny</b></td>
    <td align="center"><img src="figures/paper/erf/swin_base.png" alt="Swin Base ERF" width="100%"><br><b>Swin Base</b></td>
  </tr>
  <tr>
    <td align="center"><img src="figures/paper/erf/vmamba_small.png" alt="VMamba Small ERF" width="100%"><br><b>VMamba Small</b></td>
    <td align="center"><img src="figures/paper/erf/mambavision_t2.png" alt="MambaVision T2 ERF" width="100%"><br><b>MambaVision T2</b></td>
  </tr>
</table>

## Data Splits

Splits are chronological. Samples are retained only when the image, complete weather history, and future target are all available.

| Dataset | Train | Validation | Test | Test year | History represented by 40 steps |
|---|---:|---:|---:|---:|---|
| Folsom | 385,115 | 47,598 | 224,022 | 2016 | Approximately 39 minutes |
| NREL | 580 | 64 | 313 | 2020 | Approximately 6.5 hours |

Dataset files are not distributed in this repository. Update the dataset roots in the YAML configurations for your environment.

---

## Quick Start

### 1. Clone and create an environment

```bash
git clone https://github.com/Oshadha345/irradiance_benchmark.git
cd irradiance_benchmark

conda create -n irradiance_benchmark python=3.10 -y
conda activate irradiance_benchmark
python -m pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build that matches the CUDA toolkit available on your machine before building Spatial Mamba kernels.

### 2. Fetch backbone sources and initialization weights

```bash
export PYTHONNOUSERSITE=1
export PYTHON_BIN="$(which python)"
bash setup.sh
```

To prepare the other backbones without compiling Spatial Mamba custom kernels:

```bash
SKIP_SPATIAL_MAMBA_BUILD=1 bash setup.sh
```

Swin and ConvNeXt are instantiated through `timm`. VMamba, MambaVision, and Spatial Mamba use their official model definitions under `models/backbones/`.

### 3. Train one strict-protocol experiment

The exclusive launcher serializes work on the selected GPU and applies the camera-ready `strict_v1` overrides.

```bash
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHON_BIN="$(which python)"

GPU_INDEX=1 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh \
  --config configs/folsom_vmamba_small.yaml \
  --comment "folsom_vmamba_small_release"
```

### 4. Evaluate, benchmark efficiency, and generate ERF

```bash
export FOLSOM_ERF_IMAGE="/absolute/path/to/a/folsom/sky_frame.jpg"
export RUN_DIR="results/folsom/<completed_vmamba_small_run>"

"${PYTHON_BIN}" scripts/postprocess.py \
  --config configs/folsom_vmamba_small.yaml \
  --run-dir "${RUN_DIR}" \
  --input-image "${FOLSOM_ERF_IMAGE}"
```

`postprocess.py` performs test evaluation, parameter/FLOP/FPS measurement, and ERF generation. The efficiency protocol uses batch size 4, 10 warm-up iterations, and 50 timed iterations.

### 5. Run the complete roadmap

```bash
PYTHON_BIN="${PYTHON_BIN}" python scripts/orchestrate_roadmap.py \
  --roadmap docs/EXPERIMENT_PLAN.md \
  --gpu-index 1
```

The detailed experiment order and centralized logger are maintained in [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md).

---

## Repository Layout

```text
irradiance_benchmark/
├── configs/                 # Folsom and NREL experiment configurations
├── datasets/                # Chronological dataset loaders
├── docs/                    # Experiment roadmap and commands
├── figures/paper/           # Camera-ready architecture and ERF figures
├── models/
│   ├── backbones/           # Official Mamba-family definitions
│   ├── fusion.py            # Concatenation fusion and regression head
│   ├── model.py             # Unified multimodal model
│   └── wrappers.py          # Timm and Mamba encoder adapters
├── scripts/
│   ├── orchestrate_roadmap.py
│   ├── postprocess.py
│   └── train_exclusive.sh
├── utils/                   # Metrics, runtime, pipeline, and ERF utilities
├── setup.sh
└── train.py
```

## Result Artifacts

Each strict run is written under:

```text
results/<dataset>/<model>_<comment>_strict_v1/
├── best.ckpt
├── last.ckpt
├── config.yaml
├── best_val_metrics.json
├── test_metrics.json
├── efficiency_report.json
└── erf_overlay.png
```

The `results/`, `weights/`, dataset files, caches, and local environments are intentionally excluded by `.gitignore`.

## Model Weights

The 38 camera-ready inference checkpoints, portable configurations, metrics, efficiency reports, and SHA-256 manifest are available in the [Hugging Face model repository](https://huggingface.co/OoshadhaSam/solar-irradiance-visual-backbone-benchmark). Checkpoint artifacts are released under CC BY-NC-SA 4.0; datasets and independently licensed source code are not covered by that checkpoint license.

The files downloaded by `setup.sh` are upstream ImageNet initialization weights and are not the trained MERCon checkpoints.

## Citation

The accepted MERCon 2026 manuscript is available on [arXiv](https://arxiv.org/abs/2607.23633).

```bibtex
@misc{samarakoon2026controlledvisualbackbonebenchmarkmultimodal,
  title         = {A Controlled Visual-Backbone Benchmark for Multimodal Short-Term Solar Irradiance Forecasting},
  author        = {Oshadha Samarakoon and Dushan Herath and Ishara Ranmandala and Dilshara Herath and Roshan Godaliyadda and Parakrama Ekanayake and Vijitha Herath},
  year          = {2026},
  eprint        = {2607.23633},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  url           = {https://arxiv.org/abs/2607.23633}
}
```

## Backbone Sources

We thank the authors and maintainers of:

- [VMamba](https://github.com/MzeroMiko/VMamba)
- [MambaVision](https://github.com/NVlabs/MambaVision)
- [Spatial-Mamba](https://github.com/EdwardChasel/Spatial-Mamba)
- [timm](https://github.com/huggingface/pytorch-image-models) for ConvNeXt and Swin

---

<div align="center">

**[Explore the paper website](https://oshadha345.github.io/irradiance_benchmark/)**

</div>
