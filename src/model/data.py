"""Create leakage-safe feature splits and PyTorch data loaders for demand forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset


# These values are available when predicting the next hour; the target is intentionally excluded.
FEATURE_NAMES = (
    "zone_id",
    "pickup_count",
    "hour",
    "day_of_week",
    "is_weekend",
    "previous_hour_demand",
    "demand_24h_ago",
    "rolling_3h_mean",
    "rolling_24h_mean",
)


@dataclass
class DatasetSplits:
    """Hold normalized splits and the training-only metadata needed to reproduce them."""

    train: TensorDataset
    validation: TensorDataset
    test: TensorDataset
    baseline_mae: float
    baseline_rmse: float
    preprocessor: dict[str, list[str] | list[float]]
    split_metadata: dict[str, int | str]


def load_feature_splits(config: dict, project_root: Path) -> DatasetSplits:
    """Build chronological, normalized datasets without using future observations in features."""
    data_config = config["data"]
    paths = sorted((project_root / data_config["raw_data_dir"]).glob(data_config["file_pattern"]))
    if not paths:
        raise FileNotFoundError(f"No files matched {data_config['raw_data_dir']}/{data_config['file_pattern']}")

    trips = pd.concat(
        (pd.read_parquet(path, columns=["PULocationID", "tpep_pickup_datetime"]) for path in paths),
        ignore_index=True,
    ).dropna()
    trips = trips.rename(columns={"PULocationID": "zone_id", "tpep_pickup_datetime": "pickup_timestamp"})
    trips = trips.loc[trips["pickup_timestamp"].between(data_config["start"], data_config["end"], inclusive="left")]
    if trips.empty:
        raise ValueError("The configured date range contains no trips.")

    trips["hour_timestamp"] = trips["pickup_timestamp"].dt.floor("h")
    demand = trips.groupby(["zone_id", "hour_timestamp"], as_index=False).size().rename(columns={"size": "pickup_count"})
    hourly_index = pd.MultiIndex.from_product(
        [demand["zone_id"].sort_values().unique(), pd.date_range(demand["hour_timestamp"].min(), demand["hour_timestamp"].max(), freq="h")],
        names=["zone_id", "hour_timestamp"],
    )
    features = demand.set_index(["zone_id", "hour_timestamp"]).reindex(hourly_index, fill_value=0).reset_index()
    features = features.sort_values(["zone_id", "hour_timestamp"])
    features["hour"] = features["hour_timestamp"].dt.hour
    features["day_of_week"] = features["hour_timestamp"].dt.dayofweek
    features["is_weekend"] = (features["day_of_week"] >= 5).astype("int8")

    by_zone = features.groupby("zone_id")["pickup_count"]
    # Shift before rolling so neither feature can see the demand it predicts.
    features["previous_hour_demand"] = by_zone.shift(1)
    features["demand_24h_ago"] = by_zone.shift(25)
    features["rolling_3h_mean"] = by_zone.transform(lambda values: values.shift(1).rolling(3, min_periods=3).mean())
    features["rolling_24h_mean"] = by_zone.transform(lambda values: values.shift(1).rolling(24, min_periods=24).mean())
    features["target"] = by_zone.shift(-1)
    features = features.dropna().copy()

    timestamps = features["hour_timestamp"].drop_duplicates().sort_values().to_numpy()
    train_end = timestamps[int(len(timestamps) * data_config["train_fraction"])]
    validation_end = timestamps[int(len(timestamps) * (data_config["train_fraction"] + data_config["validation_fraction"]))]
    train = features.loc[features["hour_timestamp"] < train_end]
    validation = features.loc[features["hour_timestamp"].between(train_end, validation_end, inclusive="left")]
    test = features.loc[features["hour_timestamp"] >= validation_end]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Chronological split produced an empty dataset.")

    mean = train.loc[:, FEATURE_NAMES].mean()
    std = train.loc[:, FEATURE_NAMES].std().replace(0, 1)
    baseline_errors = test["target"] - test["demand_24h_ago"]
    baseline_mae = float(baseline_errors.abs().mean())
    baseline_rmse = float(np.sqrt(np.mean(baseline_errors**2)))
    split_frames = {"train": train, "validation": validation, "test": test}
    split_metadata = {
        f"{name}_rows": len(frame)
        for name, frame in split_frames.items()
    } | {
        f"{name}_{boundary}_date": frame["hour_timestamp"].agg(aggregation).isoformat()
        for name, frame in split_frames.items()
        for boundary, aggregation in (("start", "min"), ("end", "max"))
    }
    # The logged values are ordered exactly as the tensors passed to the model.
    preprocessor = {
        "feature_names": list(FEATURE_NAMES),
        "mean": [float(mean[name]) for name in FEATURE_NAMES],
        "std": [float(std[name]) for name in FEATURE_NAMES],
    }
    return DatasetSplits(
        train=_to_dataset(train, mean, std),
        validation=_to_dataset(validation, mean, std),
        test=_to_dataset(test, mean, std),
        baseline_mae=baseline_mae,
        baseline_rmse=baseline_rmse,
        preprocessor=preprocessor,
        split_metadata=split_metadata,
    )


def _to_dataset(frame: pd.DataFrame, mean: pd.Series, std: pd.Series) -> TensorDataset:
    """Convert one split to float tensors using statistics learned from training data only."""
    features = ((frame.loc[:, FEATURE_NAMES] - mean) / std).to_numpy(dtype=np.float32)
    targets = frame["target"].to_numpy(dtype=np.float32).reshape(-1, 1)
    return TensorDataset(torch.from_numpy(features), torch.from_numpy(targets))
