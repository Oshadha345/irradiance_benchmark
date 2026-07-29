from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

from .runtime import PROJECT_ROOT, model_slug, slugify_comment


STRICT_PROTOCOL_NAME = "strict_v1"
STRICT_EPOCHS = 8
STRICT_IMAGE_SIZE = 224
STRICT_SEQUENCE_LENGTH = 40
STRICT_TRAIN_BATCH_SIZE = 32
STRICT_EFFICIENCY_BATCH_SIZE = 4
STRICT_PRIMARY_HORIZON = 10
STRICT_SEED = 42


STRICT_SPLIT_WINDOWS: dict[str, dict[str, str]] = {
    "folsom": {
        "trainval_start": "2014-01-01T00:00:00",
        "trainval_end": "2015-12-31T23:59:59",
        "test_start": "2016-01-01T00:00:00",
        "test_end": "2016-12-31T23:59:59",
    },
    "nrel": {
        "trainval_start": "2018-01-01T00:00:00",
        "trainval_end": "2019-12-31T23:59:59",
        "test_start": "2020-01-01T00:00:00",
        "test_end": "2020-12-31T23:59:59",
    },
}


def apply_strict_protocol(
    config: Dict[str, Any],
    *,
    protocol_name: str = STRICT_PROTOCOL_NAME,
) -> Dict[str, Any]:
    strict = deepcopy(config)
    strict.setdefault("benchmark", {})
    strict.setdefault("data", {})
    strict.setdefault("model", {})
    strict.setdefault("training", {})

    dataset = str(strict["data"]["dataset_type"]).lower()
    if dataset not in STRICT_SPLIT_WINDOWS:
        raise ValueError(f"Unsupported dataset for strict protocol: {dataset}")

    # Only the visual encoder backbone may vary across benchmark runs.
    strict["benchmark"].update(
        {
            "protocol": protocol_name,
            "strict": True,
            "varying_component": "visual_encoder_backbone_only",
            "fixed_epochs": STRICT_EPOCHS,
            "fixed_image_size": STRICT_IMAGE_SIZE,
            "fixed_sequence_length": STRICT_SEQUENCE_LENGTH,
            "fixed_train_batch_size": STRICT_TRAIN_BATCH_SIZE,
            "fixed_efficiency_batch_size": STRICT_EFFICIENCY_BATCH_SIZE,
            "fixed_primary_horizon_minutes": STRICT_PRIMARY_HORIZON,
            "fixed_seed": STRICT_SEED,
        }
    )

    strict["data"]["image_size"] = STRICT_IMAGE_SIZE
    strict["data"]["sequence_length"] = STRICT_SEQUENCE_LENGTH
    strict["model"]["horizons"] = [STRICT_PRIMARY_HORIZON]
    strict["data"]["batch_size"] = STRICT_TRAIN_BATCH_SIZE
    strict["data"]["train_stride"] = 1
    strict["data"]["val_stride"] = 1
    strict["data"]["test_stride"] = 1
    strict["data"]["split_windows"] = deepcopy(STRICT_SPLIT_WINDOWS[dataset])
    strict["data"].pop("years", None)

    strict["training"]["auto_batch_size"] = False
    strict["training"]["epochs"] = STRICT_EPOCHS
    strict["training"]["min_epochs"] = STRICT_EPOCHS
    strict["training"]["gradient_accumulation_steps"] = 1
    strict["training"]["early_stop_patience"] = 0
    strict["training"]["early_stop_min_delta"] = 0.0
    strict["training"]["seed"] = STRICT_SEED
    strict["training"].pop("max_total_train_seconds", None)
    strict["training"].pop("max_epoch_seconds", None)
    strict["training"].pop("batch_size_candidates", None)
    strict["training"].pop("batch_size_probe_min", None)
    strict["training"].pop("batch_size_probe_max", None)
    strict["training"].pop("batch_size_probe_warmup", None)
    strict["training"].pop("batch_size_probe_iters", None)
    strict["training"].pop("batch_size_probe_headroom_gib", None)
    strict["training"].pop("batch_size_probe_headroom_ratio", None)

    return strict


def strict_run_name(
    config: Dict[str, Any],
    comment: str,
    *,
    protocol_name: str = STRICT_PROTOCOL_NAME,
) -> str:
    parts = [model_slug(config)]
    comment_slug = slugify_comment(comment)
    if comment_slug:
        parts.append(comment_slug)
    parts.append(protocol_name)
    return "_".join(parts)


def strict_run_dir(
    config: Dict[str, Any],
    comment: str,
    *,
    output_root: str | Path | None = None,
    protocol_name: str = STRICT_PROTOCOL_NAME,
) -> Path:
    dataset = str(config["data"]["dataset_type"]).lower()
    root = Path(output_root or PROJECT_ROOT / "results")
    return root / dataset / strict_run_name(config, comment, protocol_name=protocol_name)
