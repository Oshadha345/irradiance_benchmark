# GPU 1 Folsom Mamba Core

This subset starts immediately after `folsom_swin_base_baseline` and covers the
remaining non-MambaVision Folsom experiments.

- [ ] `GPU_INDEX=1 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_vmamba_tiny.yaml --comment "folsom_vmamba_tiny_baseline"`
- [ ] `GPU_INDEX=1 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_vmamba_small.yaml --comment "folsom_vmamba_small_baseline"`
- [ ] `GPU_INDEX=1 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_vmamba_base.yaml --comment "folsom_vmamba_base_baseline"`
- [ ] `GPU_INDEX=1 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_spatial_mamba_tiny.yaml --comment "folsom_spatial_mamba_tiny_baseline"`
- [ ] `GPU_INDEX=1 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_spatial_mamba_small.yaml --comment "folsom_spatial_mamba_small_baseline"`
- [ ] `GPU_INDEX=1 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_spatial_mamba_base.yaml --comment "folsom_spatial_mamba_base_baseline"`
