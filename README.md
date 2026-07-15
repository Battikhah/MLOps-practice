# Taxi demand training

Install the dependencies, then run the experiment grid:

```bash
python -m src.model.train
```

Edit `config/experiments.yaml` to add values for any hyperparameter. The trainer runs every combination and records each trial separately in MLflow:

```bash
python -m src.model.train --config config/experiments.yaml
```

Runs, metrics, artifacts, and the local model registry are stored in `mlflow.db` and `mlartifacts/`.
