"""Train, evaluate, and register reproducible PyTorch demand models with MLflow."""

from __future__ import annotations

import argparse
from copy import deepcopy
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

from src.model.data import FEATURE_NAMES, load_feature_splits
from src.model.model import DemandRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]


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
        config["run_name"] = f"trial-{number}"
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


def run_experiment(config: dict) -> dict[str, float]:
    """Execute the complete data-to-registry flow for one reproducible configuration."""
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    # MLflow 3 requires a database backend for new local tracking stores and registry aliases.
    tracking_uri = f"sqlite:///{(PROJECT_ROOT / config['mlflow']['tracking_db']).resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    splits = load_feature_splits(config, PROJECT_ROOT)
    train_loader = DataLoader(splits.train, batch_size=config["batch_size"], shuffle=True)
    validation_loader = DataLoader(splits.validation, batch_size=config["batch_size"])
    test_loader = DataLoader(splits.test, batch_size=config["batch_size"])
    device = torch.device(config["device"])
    model = DemandRegressor(len(FEATURE_NAMES), config["hidden_sizes"], config["dropout"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    loss_fn = nn.HuberLoss()

    with mlflow.start_run(run_name=config["run_name"]) as run:
        mlflow.log_params({
            "learning_rate": config["learning_rate"], "batch_size": config["batch_size"], "epochs": config["epochs"],
            "dropout": config["dropout"], "hidden_size": " -> ".join(map(str, config["hidden_sizes"])), "optimizer": "adam",
            "weight_decay": config["weight_decay"], "seed": config["seed"],
        })
        best_epoch, best_validation_loss = 0, float("inf")
        training_start = time.perf_counter()
        for epoch in range(1, config["epochs"] + 1):
            train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
            validation = evaluate(model, validation_loader, loss_fn, device)
            mlflow.log_metrics({"train_loss": train_loss, "validation_loss": validation["loss"], "validation_mae": validation["mae"]}, step=epoch)
            # Validation loss selects the best epoch without using the held-out test split.
            if validation["loss"] < best_validation_loss:
                best_epoch, best_validation_loss = epoch, validation["loss"]
        training_duration_seconds = time.perf_counter() - training_start

        test = evaluate(model, test_loader, loss_fn, device)
        results = {
            "baseline_mae": splits.baseline_mae,
            "baseline_rmse": splits.baseline_rmse,
            "test_mae": test["mae"],
            "test_rmse": test["rmse"],
            "best_epoch": best_epoch,
            "training_duration_seconds": training_duration_seconds,
        }
        mlflow.log_metrics(results)
        mlflow.log_dict(config, "config/config.json")
        mlflow.log_dict({"features": FEATURE_NAMES}, "features.json")
        mlflow.log_dict(results, "evaluation/results.json")
        # Export on CPU so MLflow receives an input on the same device regardless of the training accelerator.
        model = model.cpu()
        # `pt2` records a safe graph; the inferred dynamic batch dimension keeps serving batch-size independent.
        input_example = next(iter(train_loader))[0].numpy()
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
            model_info.model_uri,
            test["mae"],
            splits.baseline_mae,
            config["mlflow"]["registered_model_name"],
        )
        if is_champion:
            mlflow.set_tag("registered_model_version", version)
            mlflow.set_tag("model_status", "champion")
        elif version:
            mlflow.set_tag("registered_model_version", version)
            mlflow.set_tag("model_status", "registered")
        else:
            mlflow.set_tag("model_status", "baseline_not_beaten")
    print(json.dumps({"run_id": run.info.run_id, **results, "registered_model_version": version}, indent=2))
    return results


def parse_args() -> argparse.Namespace:
    """Accept a YAML grid that defines every requested training trial in one file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/experiments.yaml")
    return parser.parse_args()


def main() -> None:
    """Run every generated trial and keep MLflow as the system of record."""
    args = parse_args()
    for config in load_trial_configs(args.config):
        run_experiment(config)


if __name__ == "__main__":
    main()
