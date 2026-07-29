#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.benchmark import STRICT_PROTOCOL_NAME, apply_strict_protocol, strict_run_dir
from utils.gpu_control import exclusive_gpu
from utils.runtime import load_config, load_json, model_slug, save_json, slugify_comment


DEFAULT_ERF_IMAGES = {
    "folsom": "/storage2/CV_Irradiance/datasets/1_Folsom/2014/04/04/20140404_010659.jpg",
    "nrel": "/storage2/CV_Irradiance/datasets/4_NREL/2019_09_07/images/UTC-7_2019_09_07-09_50_22_530200.jpg",
}

TRAIN_CMD_PATTERN = re.compile(r"--config\s+([^\s`]+)\s+--comment\s+\"([^\"]+)\"")


@dataclass
class ExperimentSpec:
    config_path: Path
    comment: str
    dataset: str
    model: str
    experiment_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the strict irradiance benchmark roadmap sequentially.")
    parser.add_argument("--roadmap", type=str, default="docs/EXPERIMENT_PLAN.md", help="Markdown roadmap containing train commands.")
    parser.add_argument("--python-bin", type=str, default=os.environ.get("PYTHON_BIN") or sys.executable, help="Python interpreter used for train/postprocess.")
    parser.add_argument("--gpu-index", type=int, default=1, help="GPU index to reserve exclusively for the roadmap.")
    parser.add_argument("--gpu-poll-seconds", type=float, default=1.0, help="How frequently to poll for GPU idleness while waiting to acquire the target GPU.")
    parser.add_argument("--shared-gpu", action="store_true", help="Allow this orchestrator to share the target GPU with other sessions instead of taking the exclusive GPU lock.")
    parser.add_argument("--protocol", type=str, default=STRICT_PROTOCOL_NAME, help="Strict benchmark protocol name.")
    parser.add_argument("--state-path", type=str, default="results/orchestrator/roadmap_state.json", help="Persistent orchestration state file.")
    parser.add_argument("--generated-config-dir", type=str, default="results/orchestrator/generated_configs", help="Directory for strict configs emitted by the orchestrator.")
    parser.add_argument("--summary-dir", type=str, default="results/orchestrator", help="Directory for summary CSVs and plots.")
    parser.add_argument("--max-experiments", type=int, default=None, help="Optional cap on how many experiments to process in this run.")
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse completed or resumable run directories when present.")
    parser.add_argument("--no-reuse-existing", dest="reuse_existing", action="store_false", help="Ignore existing run directories and start fresh.")
    parser.set_defaults(reuse_existing=True)
    return parser.parse_args()


def resolve_cli_path(value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.resolve()
    if candidate.exists():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def read_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"experiments": {}, "created_at": datetime.now().isoformat()}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_state(state: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=False)


def parse_roadmap(path: Path) -> list[ExperimentSpec]:
    experiments: list[ExperimentSpec] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        match = TRAIN_CMD_PATTERN.search(line)
        if not match:
            continue
        config_path = (PROJECT_ROOT / match.group(1)).resolve()
        config = load_config(config_path)
        dataset = str(config["data"]["dataset_type"]).lower()
        model = model_slug(config)
        experiment_id = f"{dataset}:{model}:{slugify_comment(match.group(2))}"
        if experiment_id in seen:
            continue
        seen.add(experiment_id)
        experiments.append(
            ExperimentSpec(
                config_path=config_path,
                comment=match.group(2),
                dataset=dataset,
                model=model,
                experiment_id=experiment_id,
            )
        )
    if not experiments:
        raise RuntimeError(f"No training commands were parsed from roadmap: {path}")
    return experiments


def resolve_input_image(dataset: str) -> str:
    env_name = f"{dataset.upper()}_ERF_IMAGE"
    return os.environ.get(env_name, DEFAULT_ERF_IMAGES[dataset])


def parse_visible_physical_gpus() -> list[int] | None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or not raw.strip():
        return None
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        return None
    visible: list[int] = []
    for token in tokens:
        if not token.isdigit():
            return None
        visible.append(int(token))
    return visible or None


def resolve_gpu_request(requested_gpu_index: int) -> tuple[int, int]:
    visible_physical = parse_visible_physical_gpus()
    if visible_physical:
        if requested_gpu_index in visible_physical:
            return requested_gpu_index, visible_physical.index(requested_gpu_index)
        if 0 <= requested_gpu_index < len(visible_physical):
            physical_gpu_index = visible_physical[requested_gpu_index]
            print(
                f"[gpu] treating requested gpu_index={requested_gpu_index} as a logical visible index "
                f"within CUDA_VISIBLE_DEVICES={','.join(str(value) for value in visible_physical)}; "
                f"physical_gpu={physical_gpu_index}"
            )
            return physical_gpu_index, requested_gpu_index
        raise RuntimeError(
            f"Requested gpu_index={requested_gpu_index}, but CUDA_VISIBLE_DEVICES exposes "
            f"physical GPU(s) {visible_physical}. Use one of those physical indices or a logical index "
            f"between 0 and {len(visible_physical) - 1}."
        )

    visible_count = torch.cuda.device_count()
    if requested_gpu_index < 0 or requested_gpu_index >= visible_count:
        raise RuntimeError(
            f"Requested gpu_index={requested_gpu_index}, but only {visible_count} CUDA device(s) are visible."
        )
    return requested_gpu_index, requested_gpu_index


def is_run_complete(run_dir: Path) -> bool:
    required = [
        run_dir / "best.ckpt",
        run_dir / "test_metrics.json",
        run_dir / "efficiency_report.json",
        run_dir / "erf_overlay.png",
        run_dir / "status.json",
    ]
    return all(path.is_file() for path in required)


def run_has_best_checkpoint(run_dir: Path) -> bool:
    return (run_dir / "best.ckpt").is_file()


def run_has_resume_checkpoint(run_dir: Path) -> bool:
    return (run_dir / "last.ckpt").is_file()


def clear_run_dir(run_dir: Path) -> None:
    if run_dir.is_dir():
        shutil.rmtree(run_dir)


def write_strict_config(
    spec: ExperimentSpec,
    config: dict[str, Any],
    output_dir: Path,
    *,
    protocol_name: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{spec.experiment_id.replace(':', '_')}_{protocol_name}.yaml"
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return destination


def run_command(command: list[str], *, env: dict[str, str]) -> None:
    print(f"[exec] {' '.join(command)}")
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def extract_metric(summary: dict[str, Any], *keys: str) -> float | None:
    current: Any = summary
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    if current is None:
        return None
    return float(current)


def generate_learning_curve(run_dir: Path) -> Path | None:
    history_path = run_dir / "history.json"
    if not history_path.is_file():
        return None
    history = load_json(history_path).get("history", [])
    if not history:
        return None

    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry["train_loss"] for entry in history]
    val_rmse = [entry["val_rmse"] for entry in history]

    figure, axis_left = plt.subplots(figsize=(7, 4))
    axis_left.plot(epochs, train_loss, color="#1f77b4", label="Train Loss")
    axis_left.set_xlabel("Epoch")
    axis_left.set_ylabel("Train Loss", color="#1f77b4")
    axis_left.tick_params(axis="y", labelcolor="#1f77b4")

    axis_right = axis_left.twinx()
    axis_right.plot(epochs, val_rmse, color="#d62728", label="Val RMSE")
    axis_right.set_ylabel("Val RMSE", color="#d62728")
    axis_right.tick_params(axis="y", labelcolor="#d62728")

    figure.tight_layout()
    destination = run_dir / "learning_curve.png"
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination


def summarize_run(run_dir: Path) -> dict[str, Any]:
    history = load_json(run_dir / "history.json").get("history", []) if (run_dir / "history.json").is_file() else []
    status_info = load_json(run_dir / "status.json") if (run_dir / "status.json").is_file() else {}
    test_metrics = load_json(run_dir / "test_metrics.json") if (run_dir / "test_metrics.json").is_file() else {}
    val_metrics = load_json(run_dir / "best_val_metrics.json") if (run_dir / "best_val_metrics.json").is_file() else {}
    efficiency = load_json(run_dir / "efficiency_report.json") if (run_dir / "efficiency_report.json").is_file() else {}
    config = load_config(run_dir / "config.yaml") if (run_dir / "config.yaml").is_file() else {}

    actual_mean_epoch_seconds = None
    if history:
        actual_mean_epoch_seconds = float(sum(entry.get("epoch_seconds", 0.0) for entry in history) / max(len(history), 1))

    return {
        "status_info": status_info,
        "actual_mean_epoch_seconds": actual_mean_epoch_seconds,
        "metrics": {
            "test_rmse": extract_metric(test_metrics, "ghi", "overall", "RMSE"),
            "val_rmse": extract_metric(val_metrics, "ghi", "overall", "RMSE"),
        },
        "efficiency": {
            "fps": efficiency.get("fps"),
            "params_millions": efficiency.get("params_millions"),
        },
        "protocol": config.get("benchmark", {}).get("protocol"),
        "train_batch_size": config.get("data", {}).get("batch_size"),
        "epochs": config.get("training", {}).get("epochs"),
    }


def build_summary_records(state: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for experiment_id, payload in state.get("experiments", {}).items():
        if payload.get("status") != "completed":
            continue
        records.append(
            {
                "experiment_id": experiment_id,
                "dataset": payload.get("dataset"),
                "model": payload.get("model"),
                "comment": payload.get("comment"),
                "protocol": payload.get("protocol"),
                "run_dir": payload.get("run_dir"),
                "batch_size": payload.get("train_batch_size"),
                "epochs": payload.get("epochs"),
                "epochs_completed": payload.get("status_info", {}).get("epochs_completed"),
                "stop_reason": payload.get("status_info", {}).get("stop_reason"),
                "test_rmse": payload.get("metrics", {}).get("test_rmse"),
                "val_rmse": payload.get("metrics", {}).get("val_rmse"),
                "fps": payload.get("efficiency", {}).get("fps"),
                "params_millions": payload.get("efficiency", {}).get("params_millions"),
                "actual_mean_epoch_seconds": payload.get("actual_mean_epoch_seconds"),
            }
        )
    return records


def write_summary_artifacts(state: dict[str, Any], summary_dir: Path) -> None:
    summary_dir.mkdir(parents=True, exist_ok=True)
    records = build_summary_records(state)
    if not records:
        return
    frame = pd.DataFrame.from_records(records).sort_values(["dataset", "model"])
    csv_path = summary_dir / "summary.csv"
    frame.to_csv(csv_path, index=False)

    labels = frame["experiment_id"].tolist()

    plt.figure(figsize=(max(10, len(labels) * 0.35), 4))
    plt.bar(labels, frame["test_rmse"].fillna(0.0))
    plt.xticks(rotation=90)
    plt.ylabel("Test RMSE")
    plt.tight_layout()
    plt.savefig(summary_dir / "summary_test_rmse.png", dpi=180)
    plt.close()

    plt.figure(figsize=(max(10, len(labels) * 0.35), 4))
    plt.bar(labels, frame["actual_mean_epoch_seconds"].fillna(0.0))
    plt.xticks(rotation=90)
    plt.ylabel("Epoch Seconds")
    plt.tight_layout()
    plt.savefig(summary_dir / "summary_epoch_seconds.png", dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    roadmap_path = resolve_cli_path(args.roadmap)
    state_path = resolve_cli_path(args.state_path)
    generated_config_dir = resolve_cli_path(args.generated_config_dir)
    summary_dir = resolve_cli_path(args.summary_dir)

    experiments = parse_roadmap(roadmap_path)
    if args.max_experiments is not None:
        experiments = experiments[: args.max_experiments]

    state = read_state(state_path)
    state.setdefault("experiments", {})
    state["roadmap"] = str(roadmap_path)
    state["protocol"] = args.protocol
    state["gpu_index"] = args.gpu_index
    state["strict_protocol"] = True

    if not torch.cuda.is_available():
        raise RuntimeError("The strict roadmap orchestrator expects a CUDA device.")

    physical_gpu_index, visible_gpu_index = resolve_gpu_request(args.gpu_index)
    torch.cuda.set_device(visible_gpu_index)
    print(
        f"[gpu] requested={args.gpu_index} physical={physical_gpu_index} visible={visible_gpu_index} "
        f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES') or '<all>'}"
    )

    gpu_context = nullcontext() if args.shared_gpu else exclusive_gpu(physical_gpu_index, poll_seconds=args.gpu_poll_seconds)
    if args.shared_gpu:
        print(f"[gpu] shared mode enabled on GPU {physical_gpu_index}; skipping exclusive lock and idle wait")

    with gpu_context:
        os.environ.setdefault("PYTHONNOUSERSITE", "1")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu_index)
        env["PYTHONNOUSERSITE"] = env.get("PYTHONNOUSERSITE", "1")

        for spec in experiments:
            base_config = load_config(spec.config_path)
            strict_config = apply_strict_protocol(base_config, protocol_name=args.protocol)
            tuned_config_path = write_strict_config(
                spec,
                strict_config,
                generated_config_dir,
                protocol_name=args.protocol,
            )
            run_dir = strict_run_dir(strict_config, spec.comment, output_root=PROJECT_ROOT / "results", protocol_name=args.protocol)

            if not args.reuse_existing and run_dir.exists():
                clear_run_dir(run_dir)

            if is_run_complete(run_dir):
                learning_curve = generate_learning_curve(run_dir)
                summary = summarize_run(run_dir)
                state["experiments"][spec.experiment_id] = {
                    "status": "completed",
                    "dataset": spec.dataset,
                    "model": spec.model,
                    "comment": spec.comment,
                    "config_path": str(spec.config_path),
                    "tuned_config_path": str(tuned_config_path),
                    "run_dir": str(run_dir),
                    "learning_curve": None if learning_curve is None else str(learning_curve),
                    **summary,
                    "completed_at": datetime.now().isoformat(),
                }
                write_state(state, state_path)
                write_summary_artifacts(state, summary_dir)
                continue

            if run_dir.exists() and not run_has_resume_checkpoint(run_dir) and not run_has_best_checkpoint(run_dir):
                clear_run_dir(run_dir)

            state["experiments"][spec.experiment_id] = {
                "status": "running",
                "dataset": spec.dataset,
                "model": spec.model,
                "comment": spec.comment,
                "protocol": args.protocol,
                "config_path": str(spec.config_path),
                "tuned_config_path": str(tuned_config_path),
                "run_dir": str(run_dir),
                "updated_at": datetime.now().isoformat(),
            }
            write_state(state, state_path)

            try:
                if run_has_best_checkpoint(run_dir) and not is_run_complete(run_dir):
                    run_config_path = run_dir / "config.yaml" if (run_dir / "config.yaml").is_file() else tuned_config_path
                    run_command(
                        [
                            args.python_bin,
                            "scripts/postprocess.py",
                            "--config",
                            str(run_config_path),
                            "--run-dir",
                            str(run_dir),
                            "--input-image",
                            resolve_input_image(spec.dataset),
                            "--device",
                            "cuda",
                        ],
                        env=env,
                    )
                else:
                    resume_checkpoint = run_dir / "last.ckpt" if run_has_resume_checkpoint(run_dir) else None
                    train_command = [
                        args.python_bin,
                        "train.py",
                        "--config",
                        str(tuned_config_path),
                        "--comment",
                        spec.comment,
                        "--device",
                        "cuda",
                        "--run-dir",
                        str(run_dir),
                    ]
                    if resume_checkpoint is not None:
                        train_command.extend(["--resume", str(resume_checkpoint)])
                    run_command(train_command, env=env)

                    run_config_path = run_dir / "config.yaml" if (run_dir / "config.yaml").is_file() else tuned_config_path
                    run_command(
                        [
                            args.python_bin,
                            "scripts/postprocess.py",
                            "--config",
                            str(run_config_path),
                            "--run-dir",
                            str(run_dir),
                            "--input-image",
                            resolve_input_image(spec.dataset),
                            "--device",
                            "cuda",
                        ],
                        env=env,
                    )

                learning_curve = generate_learning_curve(run_dir)
                summary = summarize_run(run_dir)
                state["experiments"][spec.experiment_id] = {
                    "status": "completed",
                    "dataset": spec.dataset,
                    "model": spec.model,
                    "comment": spec.comment,
                    "protocol": args.protocol,
                    "config_path": str(spec.config_path),
                    "tuned_config_path": str(tuned_config_path),
                    "run_dir": str(run_dir),
                    "learning_curve": None if learning_curve is None else str(learning_curve),
                    **summary,
                    "completed_at": datetime.now().isoformat(),
                }
                write_state(state, state_path)
                write_summary_artifacts(state, summary_dir)
            except Exception as exc:
                status = "failed"
                resume_checkpoint = run_dir / "last.ckpt" if run_has_resume_checkpoint(run_dir) else None
                if run_has_best_checkpoint(run_dir):
                    status = "needs_postprocess"
                elif resume_checkpoint is not None:
                    status = "interrupted"
                state["experiments"][spec.experiment_id] = {
                    "status": status,
                    "dataset": spec.dataset,
                    "model": spec.model,
                    "comment": spec.comment,
                    "protocol": args.protocol,
                    "config_path": str(spec.config_path),
                    "tuned_config_path": str(tuned_config_path),
                    "run_dir": str(run_dir),
                    "resume_checkpoint": None if resume_checkpoint is None else str(resume_checkpoint),
                    "error": str(exc),
                    "failed_at": datetime.now().isoformat(),
                }
                write_state(state, state_path)
                write_summary_artifacts(state, summary_dir)
                raise


if __name__ == "__main__":
    main()
