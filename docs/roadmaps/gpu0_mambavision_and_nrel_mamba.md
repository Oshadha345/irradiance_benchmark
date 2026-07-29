# GPU 0 MambaVision And NREL Mamba

This subset keeps GPU `0` busy with the Mamba-family experiments that do not
need to wait for the current GPU `1` Folsom run to finish.

## Folsom MambaVision

- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_mambavision_tiny.yaml --comment "folsom_mambavision_tiny_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_mambavision_tiny2.yaml --comment "folsom_mambavision_tiny2_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_mambavision_small.yaml --comment "folsom_mambavision_small_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_mambavision_base.yaml --comment "folsom_mambavision_base_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_mambavision_large.yaml --comment "folsom_mambavision_large_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/folsom_mambavision_large2.yaml --comment "folsom_mambavision_large2_baseline"`

## NREL Mamba

- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_vmamba_tiny.yaml --comment "nrel_vmamba_tiny_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_vmamba_small.yaml --comment "nrel_vmamba_small_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_vmamba_base.yaml --comment "nrel_vmamba_base_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_spatial_mamba_tiny.yaml --comment "nrel_spatial_mamba_tiny_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_spatial_mamba_small.yaml --comment "nrel_spatial_mamba_small_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_spatial_mamba_base.yaml --comment "nrel_spatial_mamba_base_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_mambavision_tiny.yaml --comment "nrel_mambavision_tiny_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_mambavision_tiny2.yaml --comment "nrel_mambavision_tiny2_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_mambavision_small.yaml --comment "nrel_mambavision_small_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_mambavision_base.yaml --comment "nrel_mambavision_base_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_mambavision_large.yaml --comment "nrel_mambavision_large_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_mambavision_large2.yaml --comment "nrel_mambavision_large2_baseline"`
