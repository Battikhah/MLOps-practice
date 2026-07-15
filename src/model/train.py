"""Train, evaluate, and register reproducible PyTorch demand models with MLflow."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
import json
import random
from pathlib import Path
import time

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from torch import nn
from torch.utils.data import DataLoader

from src.model.data import FEATURE_NAMES, DatasetSplits, load_feature_splits
from src.model.model import DemandRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TrialResult:
    """Keep the one restored validation checkpoint needed after a child run closes."""

    config: dict
    run_id: str
    best_validation_loss: float
    best_validation_mae: float
    best_epoch: int
    state_dict: dict


def load_trial_configs(path: Path) -> list[dict]:
    """Expand one YAML grid into independently loggable training configurations."""
    with path.open() as config_file:
        sweep = yaml.safe_load(config_file)
    if sweep.get("method", "grid") != "grid":
        raise ValueError("Only the 'grid' sweep method is supported.")

    parameter_values = {
        name: definition["values"] for name, definition in sweep.get("parameters", {}).items()
    }
    if not all(values for values in parameter_values.values()):
        raise ValueError("Every sweep parameter needs at least one value.")

    trials = []
    for number, values in enumerate(product(*parameter_values.values()), start=1):
        config = deepcopy(sweep["base"])
        config.update(zip(parameter_values, values))
        # Generated names keep MLflow runs distinguishable without duplicating them in configuration.
        hidden_sizes = "_".join(map(str, config["hidden_sizes"]))
        config["run_name"] = f"trial_{number:03d}_lr_{config['learning_rate']}_hidden_{hidden_sizes}"
        trials.append(config)
    return trials


def train_epoch(model: nn.Module, loader, optimizer, loss_fn: nn.Module, device: torch.device) -> float:
    """Update model weights once over the training set and return mean batch loss."""
    model.train()
    losses = []
    for features, targets in loader:
        predictions = model(features.to(device))
        loss = loss_fn(predictions, targets.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def evaluate(model: nn.Module, loader, loss_fn: nn.Module, device: torch.device) -> dict[str, float]:
    """Score a split without gradients and report loss plus regression metrics in demand units."""
    model.eval()
    losses, predictions, targets = [], [], []
    with torch.no_grad():
        for features, batch_targets in loader:
            batch_predictions = model(features.to(device)).cpu()
            losses.append(loss_fn(batch_predictions, batch_targets).item())
            predictions.append(batch_predictions.numpy())
            targets.append(batch_targets.numpy())
    errors = np.concatenate(predictions).ravel() - np.concatenate(targets).ravel()
    return {"loss": float(np.mean(losses)), "mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.mean(errors**2)))}


def register_if_better(model_uri: str, test_mae: float, baseline_mae: float, model_name: str) -> tuple[str | None, bool]:
    """Register a logged baseline-beating model and advance the champion alias only for the best MAE."""
    if test_mae >= baseline_mae:
        return None, False
    version = mlflow.register_model(model_uri, model_name)
    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(model_name, "champion")
        champion_mae = client.get_run(champion.run_id).data.metrics["test_mae"]
    except MlflowException:
        champion_mae = float("inf")
    # A baseline-beating challenger is registered, but cannot replace a stronger approved model.
    is_champion = test_mae < champion_mae
    if is_champion:
        client.set_registered_model_alias(model_name, "champion", version.version)
    return version.version, is_champion


def run_trial(config: dict, splits: DatasetSplits, device: torch.device) -> TrialResult:
    """Train one nested trial, retaining its best validation checkpoint in memory only."""
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    train_loader = DataLoader(splits.train, batch_size=config["batch_size"], shuffle=True)
    validation_loader = DataLoader(splits.validation, batch_size=config["batch_size"])
    model = DemandRegressor(len(FEATURE_NAMES), config["hidden_sizes"], config["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    loss_fn = nn.HuberLoss()

    with mlflow.start_run(run_name=config["run_name"], nested=True) as run:
        mlflow.set_tag("run_type", "hyperparameter_trial")
        mlflow.log_params({
            "learning_rate": config["learning_rate"], "batch_size": config["batch_size"], "epochs": config["epochs"],
            "dropout": config["dropout"], "hidden_size": " -> ".join(map(str, config["hidden_sizes"])),
            "optimizer": "adam", "weight_decay": config["weight_decay"], "seed": config["seed"],
        })
        best_epoch, best_validation_loss, best_validation_mae, best_state_dict = 0, float("inf"), float("inf"), None
        training_start = time.perf_counter()
        for epoch in range(1, config["epochs"] + 1):
            train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
            validation = evaluate(model, validation_loader, loss_fn, device)
            mlflow.log_metrics({"train_loss": train_loss, "validation_loss": validation["loss"], "validation_mae": validation["mae"]}, step=epoch)
            # The checkpoint criterion is validation loss; test data remains unavailable to every trial.
            if validation["loss"] < best_validation_loss:
                best_epoch, best_validation_loss, best_validation_mae = epoch, validation["loss"], validation["mae"]
                best_state_dict = deepcopy(model.state_dict())
        training_duration_seconds = time.perf_counter() - training_start
        if best_state_dict is None:
            raise RuntimeError("Training produced no validation checkpoint.")
        # Return and export the best epoch rather than whichever epoch happened to run last.
        model.load_state_dict(best_state_dict)
        mlflow.log_metrics({
            "best_validation_loss": best_validation_loss,
            "best_validation_mae": best_validation_mae,
            "best_epoch": best_epoch,
            "training_duration_seconds": training_duration_seconds,
        })
        mlflow.log_dict(config, "config/trial_config.json")
    return TrialResult(config, run.info.run_id, best_validation_loss, best_validation_mae, best_epoch, best_state_dict)


def run_experiment(configs: list[dict]) -> dict[str, float | str | None]:
    """Run one parent MLflow batch, choose by validation MAE, then test and register once."""
    if not configs:
        raise ValueError("At least one trial configuration is required.")
    config = configs[0]
    # MLflow 3 requires a database backend for new local tracking stores and registry aliases.
    tracking_uri = f"sqlite:///{(PROJECT_ROOT / config['mlflow']['tracking_db']).resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    splits = load_feature_splits(config, PROJECT_ROOT)
    device = torch.device(config["device"])
    loss_fn = nn.HuberLoss()

    with mlflow.start_run(run_name="experiment_batch") as run:
        mlflow.set_tags({"run_type": "experiment_batch", "device": str(device)})
        mlflow.log_params({
            "number_of_trials": len(configs), "selection_metric": "validation_mae", "seed": config["seed"],
            "batch_size": config["batch_size"], "epochs": config["epochs"], "optimizer": "adam", **splits.split_metadata,
        })
        training_start = time.perf_counter()
        trials = [run_trial(trial_config, splits, device) for trial_config in configs]
        best_trial = min(trials, key=lambda trial: trial.best_validation_mae)
        MlflowClient().set_tag(best_trial.run_id, "selected_as_best", "true")
        # Historical pre-Day-2 results used test-based selection and are not unbiased benchmarks.
        model = DemandRegressor(len(FEATURE_NAMES), best_trial.config["hidden_sizes"], best_trial.config["dropout"]).to(device)
        model.load_state_dict(best_trial.state_dict)
        test_loader = DataLoader(splits.test, batch_size=best_trial.config["batch_size"])
        test = evaluate(model, test_loader, loss_fn, device)
        experiment_duration_seconds = time.perf_counter() - training_start
        results = {
            "baseline_mae": splits.baseline_mae,
            "baseline_rmse": splits.baseline_rmse,
            "test_mae": test["mae"],
            "test_rmse": test["rmse"],
            "best_trial_validation_mae": best_trial.best_validation_mae,
            "best_trial_validation_loss": best_trial.best_validation_loss,
            "best_trial_epoch": best_trial.best_epoch,
            "experiment_duration_seconds": experiment_duration_seconds,
        }
        mlflow.log_metrics(results)
        mlflow.set_tag("best_child_run_id", best_trial.run_id)
        mlflow.log_dict(best_trial.config, "config/config.json")
        mlflow.log_dict({"features": FEATURE_NAMES}, "features.json")
        mlflow.log_dict(splits.preprocessor, "preprocessing/preprocessor.json")
        mlflow.log_dict(results, "evaluation/results.json")
        # Export on CPU so MLflow receives an input on the same device regardless of the training accelerator.
        model = model.cpu()
        # `pt2` records a safe graph; the inferred dynamic batch dimension keeps serving batch-size independent.
        input_example = splits.train.tensors[0][: min(5, len(splits.train))].numpy()
        with torch.no_grad():
            output_example = model(torch.from_numpy(input_example)).numpy()
        model_info = mlflow.pytorch.log_model(
            model,
            name="model",
            input_example=input_example,
            signature=infer_signature(input_example, output_example),
            serialization_format=mlflow.pytorch.SERIALIZATION_FORMAT_PT2,
        )
        version, is_champion = register_if_better(
            model_info.model_uri, test["mae"], splits.baseline_mae, config["mlflow"]["registered_model_name"],
        )
        if is_champion:
            mlflow.set_tag("registered_model_version", version)
            mlflow.set_tag("model_status", "champion")
        elif version:
            mlflow.set_tag("registered_model_version", version)
            mlflow.set_tag("model_status", "registered")
        else:
            mlflow.set_tag("model_status", "baseline_not_beaten")
    final_results = {"run_id": run.info.run_id, **results, "registered_model_version": version}
    print(json.dumps(final_results, indent=2))
    return final_results


def parse_args() -> argparse.Namespace:
    """Accept a YAML grid that defines every requested training trial in one file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/experiments.yaml")
    return parser.parse_args()


def main() -> None:
    """Run every generated trial and keep MLflow as the system of record."""
    args = parse_args()
    run_experiment(load_trial_configs(args.config))


if __name__ == "__main__":
    main()
