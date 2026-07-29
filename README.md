# Hugging Face Release Guide

This orphan branch and dedicated worktree prepare the camera-ready learned checkpoints for the public [Hugging Face model repository](https://huggingface.co/OoshadhaSam/solar-irradiance-visual-backbone-benchmark). Keeping release tooling here leaves the benchmark's `main` tree focused on training and evaluation code.

```text
irradiance_benchmark-huggingface/
├── README.md
├── MODEL_CARD.md
├── CHECKPOINT_LICENSE.md
├── prepare_release.py
├── upload.sh
└── .hf_release/               # ignored 12 GB staged release
```

The release intentionally excludes:

- upstream ImageNet initialization files under `weights/`;
- `last.ckpt` and optimizer/scheduler/scaler state;
- MambaVision L2, which is not reported in the camera-ready result table;
- the superseded NREL temporal-only run.

The complete release contains 38 inference checkpoints: 18 visual models and one temporal-only diagnostic for each dataset.

## 1. Choose the repository ID

Create or select a Hugging Face account/organization name. A suitable model repository name is:

```text
OoshadhaSam/solar-irradiance-visual-backbone-benchmark
```

The checkpoint release uses CC BY-NC-SA 4.0 because MambaVision initialization weights carry non-commercial ShareAlike terms.

## 2. Authenticate

Create a write token at <https://huggingface.co/settings/tokens>, then authenticate interactively:

```bash
hf auth login
hf auth whoami
```

Do not place the token in this repository, shell history, scripts, or chat messages.

## 3. Inspect the exact selection

```bash
cd /storage2/CV_Irradiance/Mercon_Mamba/irradiance_benchmark-huggingface
export IRRADIANCE_BENCHMARK_ROOT=/storage2/CV_Irradiance/Mercon_Mamba/irradiance_benchmark

PYTHONNOUSERSITE=1 \
/userhomes/shehan15/miniconda3/envs/solarmamba_train_1/bin/python \
  prepare_release.py \
  --repo-id "OoshadhaSam/solar-irradiance-visual-backbone-benchmark" \
  --dry-run
```

The dry run must report 38 checkpoints.

## 4. Test one conversion

Convert only Folsom VMamba Small first:

```bash
PYTHONNOUSERSITE=1 \
/userhomes/shehan15/miniconda3/envs/solarmamba_train_1/bin/python \
  prepare_release.py \
  --repo-id "OoshadhaSam/solar-irradiance-visual-backbone-benchmark" \
  --dataset folsom \
  --model vmamba-small \
  --overwrite
```

Inspect `.hf_release/irradiance-benchmark/README.md`, `manifest.json`, the portable config, metrics, and converted weights.

## 5. Stage all camera-ready weights

```bash
PYTHONNOUSERSITE=1 \
/userhomes/shehan15/miniconda3/envs/solarmamba_train_1/bin/python \
  prepare_release.py \
  --repo-id "OoshadhaSam/solar-irradiance-visual-backbone-benchmark" \
  --overwrite
```

The script reads one training checkpoint at a time and writes inference-only `safetensors`, so it does not duplicate the 29 GB of raw optimizer-bearing checkpoints.

## 6. Upload

```bash
export HF_REPO_ID="OoshadhaSam/solar-irradiance-visual-backbone-benchmark"
export HF_PRIVATE=0
bash upload.sh
```

The upload uses Hugging Face Xet and is resumable. If interrupted, rerun the same command; already uploaded chunks are deduplicated.

## 7. Review before publication

Verify all of the following on the Hub:

- 38 entries are present in `manifest.json`.
- Folsom VMamba Small and NREL Swin Tiny metrics match the paper.
- No upstream pretraining weights, raw datasets, absolute dataset paths, or optimizer states are present.
- `license: cc-by-nc-sa-4.0` is present in the model-card YAML.
- `CHECKPOINT_LICENSE.md` contains the attribution, modification statement, scope, and upstream lineage.
- The final arXiv and GitHub links are correct.

The model repository, paper website, and GitHub README now expose the final arXiv, code, and checkpoint links.
