import json
import time
import tomllib
from pathlib import Path

import torch

from src.config.load_config import _deep_merge, load_config
from src.experimentation.evaluation import evaluate
from src.pinn.checkpoint import load_checkpoint, save_checkpoint
from src.pinn.data_prep import prep_training_data
from src.pinn.model import PINN
from src.pinn.train import train
from src.solver.snapshots import extract_snapshots
from src.solver.solver import solve

SNAPSHOT_SENSITIVITY_DIR = Path("data/sensitivity")


def run_experiments(sensitivity=False):
    if sensitivity:
        config_dir = Path("experiments/configs/sensitivity")
        results_dir = Path("experiments/sensitivity/results")
    else:
        config_dir = Path("experiments/configs")
        results_dir = Path("experiments/results")

    experiment_files = list(config_dir.glob("*.toml"))
    results_dir.mkdir(parents=True, exist_ok=True)

    base_config = load_config()
    solver_data = solve(base_config)

    # default mode: extract snapshots once from base config (cached)
    if not sensitivity:
        extract_snapshots(solver_data, base_config)

    for experiment_file in experiment_files:
        print(f"\n{'=' * 60}")
        print(f"Running: {experiment_file.stem}")
        print(f"{'=' * 60}")
        with open(experiment_file, "rb") as f:
            overrides = tomllib.load(f)

        config = _deep_merge(base_config, overrides)

        # sensitivity mode: extract snapshots per-run (config-specific times)
        if sensitivity:
            extract_snapshots(solver_data, config, save_dir=SNAPSHOT_SENSITIVITY_DIR)
            config["path"]["experiments"] = "experiments/sensitivity"
            config["path"]["models"] = "models/sensitivity"

        torch.manual_seed(config["general"]["seed"])
        device = torch.device(
            config["general"]["device"] if torch.cuda.is_available() else "cpu"
        )
        print(f"Using device: {device}")

        model = PINN(config)
        model.to(device)

        loaded = load_checkpoint(model, config)

        if loaded is None:
            print("No checkpoint found — training from scratch")
            snapshot_dir = SNAPSHOT_SENSITIVITY_DIR if sensitivity else None
            data = prep_training_data(config, snapshot_dir=snapshot_dir)

            start = time.time()
            history, stop_info = train(model, data, config, experiment=True)  # type: ignore
            save_checkpoint(model, config)
            elapsed = time.time() - start
            print(f"Training completed in {elapsed:.1f}s")

            history_path = results_dir / f"{experiment_file.stem}_history.json"
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)
        else:
            print("Model loaded from checkpoint — skipping training")
            # preserve training metadata from previous run if available
            existing_results = results_dir / f"{experiment_file.stem}_results.json"
            if existing_results.exists():
                with open(existing_results) as f:
                    prev = json.load(f)
                stop_info = prev.get("stop_info")
                elapsed = prev.get("train_time_s")
            else:
                stop_info, elapsed = None, None

        results = evaluate(model, solver_data, config)
        print(f"Results for {experiment_file.stem}: {results}")

        # human-readable results
        results_path = results_dir / f"{experiment_file.stem}_results.txt"
        with open(results_path, "w") as f:
            f.write(f"Experiment: {experiment_file.stem}\n")
            f.write(
                f"This experiment ({experiment_file.stem}) had the following results:\n\n"
            )
            for k, v in results.items():
                f.write(f"  {k}: {float(v):.4f}\n")

        # JSON results for plotting
        summary = {k: float(v) for k, v in results.items()}
        summary["train_time_s"] = elapsed  # type: ignore
        summary["stop_info"] = stop_info  # type: ignore
        results_path = results_dir / f"{experiment_file.stem}_results.json"
        with open(results_path, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sensitivity", action="store_true", help="Run sensitivity sweep configs"
    )
    args = parser.parse_args()
    run_experiments(sensitivity=args.sensitivity)
