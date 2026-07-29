# GPU 0 NREL Non-Mamba

This subset isolates the NREL ConvNeXt and Swin experiments onto their own
shared GPU `0` orchestration lane.

- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_convnext_tiny.yaml --comment "nrel_convnext_tiny_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_convnext_small.yaml --comment "nrel_convnext_small_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_convnext_base.yaml --comment "nrel_convnext_base_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_convnext_large.yaml --comment "nrel_convnext_large_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_swin_tiny.yaml --comment "nrel_swin_tiny_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_swin_small.yaml --comment "nrel_swin_small_baseline"`
- [ ] `GPU_INDEX=0 PYTHON_BIN="${PYTHON_BIN}" bash scripts/train_exclusive.sh --config configs/nrel_swin_base.yaml --comment "nrel_swin_base_baseline"`
