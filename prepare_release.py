#!/usr/bin/env python3
"""Build a portable Hugging Face release from camera-ready result folders."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import save_file


RELEASE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(
    os.environ.get("IRRADIANCE_BENCHMARK_ROOT", RELEASE_ROOT.parent / "irradiance_benchmark")
).expanduser().resolve()

# This is the exact learned-model set reported in the camera-ready table.
VISUAL_RUNS = {
    "convnext-tiny": "convnext_tiny_tiny_{dataset}_convnext_tiny_baseline_strict_v1",
    "convnext-small": "convnext_small_small_{dataset}_convnext_small_baseline_strict_v1",
    "convnext-base": "convnext_base_base_{dataset}_convnext_base_baseline_strict_v1",
    "convnext-large": "convnext_large_large_{dataset}_convnext_large_baseline_strict_v1",
    "swin-tiny": "swin_tiny_patch4_window7_224_tiny_{dataset}_swin_tiny_baseline_strict_v1",
    "swin-small": "swin_small_patch4_window7_224_small_{dataset}_swin_small_baseline_strict_v1",
    "swin-base": "swin_base_patch4_window7_224_base_{dataset}_swin_base_baseline_strict_v1",
    "vmamba-tiny": "vmamba_tiny_{dataset}_vmamba_tiny_baseline_strict_v1",
    "vmamba-small": "vmamba_small_{dataset}_vmamba_small_baseline_strict_v1",
    "vmamba-base": "vmamba_base_{dataset}_vmamba_base_baseline_strict_v1",
    "spatial-mamba-tiny": "spatial_mamba_tiny_{dataset}_spatial_mamba_tiny_baseline_strict_v1",
    "spatial-mamba-small": "spatial_mamba_small_{dataset}_spatial_mamba_small_baseline_strict_v1",
    "spatial-mamba-base": "spatial_mamba_base_{dataset}_spatial_mamba_base_baseline_strict_v1",
    "mambavision-tiny": "mambavision_tiny_{dataset}_mambavision_tiny_baseline_strict_v1",
    "mambavision-tiny2": "mambavision_tiny2_{dataset}_mambavision_tiny2_baseline_strict_v1",
    "mambavision-small": "mambavision_small_{dataset}_mambavision_small_baseline_strict_v1",
    "mambavision-base": "mambavision_base_{dataset}_mambavision_base_baseline_strict_v1",
    "mambavision-large": "mambavision_large_{dataset}_mambavision_large_baseline_strict_v1",
}

TEMPORAL_RUNS = {
    "folsom": "zero_na_folsom_temporal_only_baseline_tmux_strict_v1",
    "nrel": "zero_na_nrel_temporal_only_vsplit10_strict_v1",
}

METADATA_FILES = (
    "best_val_metrics.json",
    "test_metrics.json",
    "efficiency_report.json",
    "erf_overlay.png",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output", type=Path, default=RELEASE_ROOT / ".hf_release" / "irradiance-benchmark")
    parser.add_argument(
        "--repo-id",
        default="OoshadhaSam/solar-irradiance-visual-backbone-benchmark",
    )
    parser.add_argument("--dataset", choices=("all", "folsom", "nrel"), default="all")
    parser.add_argument("--model", action="append", choices=tuple(VISUAL_RUNS) + ("temporal-only",))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Refresh README and license notice in an existing staged release without converting checkpoints",
    )
    return parser.parse_args()


def selected_runs(dataset: str, models: set[str] | None) -> list[tuple[str, str]]:
    runs = [
        (slug, pattern.format(dataset=dataset))
        for slug, pattern in VISUAL_RUNS.items()
        if models is None or slug in models
    ]
    if models is None or "temporal-only" in models:
        runs.append(("temporal-only", TEMPORAL_RUNS[dataset]))
    return runs


def load_checkpoint(path: Path) -> dict[str, Any]:
    kwargs = {"map_location": "cpu", "weights_only": False}
    try:
        return torch.load(path, mmap=True, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)


def clean_state_dict(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    raw = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if not isinstance(value, torch.Tensor):
            continue
        clean_key = key.replace("_orig_mod.", "").replace("module.", "")
        # Safetensors rejects shared storage. Some wrappers register the final
        # visual stage through a second module path, so preserve both strict-load
        # keys while giving each serialized tensor independent storage.
        cleaned[clean_key] = value.detach().cpu().contiguous().clone()
    if not cleaned:
        raise ValueError("Checkpoint does not contain a tensor state dictionary")
    return cleaned


def sanitized_config(source: Path, destination: Path, *, inference: bool) -> None:
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["env"] = "release" if inference else config.get("env")
    config["device"] = None
    data = config.setdefault("data", {})
    for key in ("local_root", "server_root", "csv_path", "image_root"):
        if key in data:
            data[key] = None
    visual = config.setdefault("visual", {})
    original_weight_path = visual.get("weight_path")
    if inference:
        visual["pretrained"] = False
        visual["weight_path"] = None
    elif original_weight_path:
        visual["weight_path"] = f"weights/{Path(original_weight_path).name}"
    destination.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_release_metadata(output: Path, repo_id: str) -> None:
    template_dir = Path(__file__).parent
    template = (template_dir / "MODEL_CARD.md").read_text(encoding="utf-8")
    (output / "README.md").write_text(template.replace("__REPO_ID__", repo_id), encoding="utf-8")
    shutil.copy2(template_dir / "CHECKPOINT_LICENSE.md", output / "CHECKPOINT_LICENSE.md")


def validate_sources(results_root: Path, datasets: list[str], models: set[str] | None) -> list[tuple[str, str, Path]]:
    selected: list[tuple[str, str, Path]] = []
    errors: list[str] = []
    for dataset in datasets:
        for slug, run_name in selected_runs(dataset, models):
            run_dir = results_root / dataset / run_name
            required = ("best.ckpt", "config.yaml", "test_metrics.json")
            missing = [name for name in required if not (run_dir / name).is_file()]
            if missing:
                errors.append(f"{run_dir}: missing {', '.join(missing)}")
            selected.append((dataset, slug, run_dir))
    if errors:
        raise FileNotFoundError("Release source validation failed:\n" + "\n".join(errors))
    return selected


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if args.metadata_only:
        manifest_path = output / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Existing staged release not found at {output}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("repo_id") != args.repo_id:
            manifest["repo_id"] = args.repo_id
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        write_release_metadata(output, args.repo_id)
        print(f"[done] refreshed release metadata at {output}")
        return

    datasets = ["folsom", "nrel"] if args.dataset == "all" else [args.dataset]
    models = set(args.model) if args.model else None
    selected = validate_sources(args.results_root.resolve(), datasets, models)
    raw_size = sum((run_dir / "best.ckpt").stat().st_size for _, _, run_dir in selected)
    print(f"[selection] {len(selected)} checkpoints, raw training size {raw_size / 2**30:.2f} GiB")
    for dataset, slug, run_dir in selected:
        print(f"  {dataset}/{slug} <- {run_dir.name}")
    if args.dry_run:
        return

    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {output}. Use --overwrite to replace it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    write_release_metadata(output, args.repo_id)

    manifest: dict[str, Any] = {
        "format_version": 1,
        "paper": "A Controlled Visual-Backbone Benchmark for Multimodal Short-Term Solar Irradiance Forecasting",
        "protocol": "strict_v1",
        "repo_id": args.repo_id,
        "models": [],
    }

    for index, (dataset, slug, run_dir) in enumerate(selected, start=1):
        print(f"[{index}/{len(selected)}] converting {dataset}/{slug}")
        destination = output / "checkpoints" / dataset / slug
        destination.mkdir(parents=True)
        checkpoint = load_checkpoint(run_dir / "best.ckpt")
        state_dict = clean_state_dict(checkpoint)
        weight_path = destination / "model.safetensors"
        save_file(
            state_dict,
            weight_path,
            metadata={
                "format": "pt",
                "dataset": dataset,
                "model": slug,
                "protocol": "strict_v1",
                "source_run": run_dir.name,
            },
        )
        sanitized_config(run_dir / "config.yaml", destination / "training_config.yaml", inference=False)
        sanitized_config(run_dir / "config.yaml", destination / "config.yaml", inference=True)
        copied = []
        for filename in METADATA_FILES:
            source = run_dir / filename
            if source.is_file():
                shutil.copy2(source, destination / filename)
                copied.append(filename)
        manifest["models"].append(
            {
                "dataset": dataset,
                "model": slug,
                "source_run": run_dir.name,
                "epoch": checkpoint.get("epoch"),
                "best_val_rmse": checkpoint.get("best_val_rmse"),
                "weights": str(weight_path.relative_to(output)),
                "size_bytes": weight_path.stat().st_size,
                "sha256": sha256(weight_path),
                "metadata_files": copied,
            }
        )
        del checkpoint, state_dict

    manifest["total_size_bytes"] = sum(model["size_bytes"] for model in manifest["models"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[done] release staged at {output}")
    print(f"[done] inference weights: {manifest['total_size_bytes'] / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
