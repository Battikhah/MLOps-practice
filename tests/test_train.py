"""Verify that the YAML experiment grid creates independent training trials."""

from pathlib import Path
from itertools import product
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch
import yaml
from torch.utils.data import TensorDataset

from src.model.data import FEATURE_NAMES, DatasetSplits
from src.model.model import DemandRegressor
from src.model.train import TrialResult, load_trial_configs, run_experiment, run_trial


class LoadTrialConfigsTests(TestCase):
    """Cover the sweep expansion that replaces one JSON file per experiment."""

    def test_expands_every_parameter_combination(self) -> None:
        """Keep an added candidate value from silently skipping a training run."""
        path = Path("config/experiments.yaml")
        trials = load_trial_configs(path)
        with path.open() as config_file:
            parameters = yaml.safe_load(config_file)["parameters"]
        expected_combinations = list(product(*(item["values"] for item in parameters.values())))

        self.assertEqual(len(trials), len(expected_combinations))
        self.assertEqual(
            {trial["run_name"] for trial in trials},
            {
                f"trial_{number:03d}_lr_{combination[0]}_hidden_{'_'.join(map(str, combination[1]))}"
                for number, combination in enumerate(expected_combinations, start=1)
            },
        )
        self.assertEqual(
            {tuple((name, str(trial[name])) for name in parameters) for trial in trials},
            {
                tuple((name, str(value)) for name, value in zip(parameters, combination))
                for combination in expected_combinations
            },
        )


class TrainingWorkflowTests(TestCase):
    """Keep the Day 2 selection boundary from drifting back onto the test set."""

    def setUp(self) -> None:
        """Build tiny in-memory splits that make orchestration tests independent of taxi data."""
        features = torch.zeros((4, len(FEATURE_NAMES)))
        targets = torch.zeros((4, 1))
        dataset = TensorDataset(features, targets)
        self.splits = DatasetSplits(
            train=dataset,
            validation=dataset,
            test=dataset,
            baseline_mae=3.0,
            baseline_rmse=4.0,
            preprocessor={"feature_names": list(FEATURE_NAMES), "mean": [0.0] * len(FEATURE_NAMES), "std": [1.0] * len(FEATURE_NAMES)},
            split_metadata={"train_rows": 4, "validation_rows": 4, "test_rows": 4, "train_start_date": "2026-01-01", "train_end_date": "2026-01-02", "validation_start_date": "2026-01-03", "validation_end_date": "2026-01-03", "test_start_date": "2026-01-04", "test_end_date": "2026-01-04"},
        )
        self.config = {
            "run_name": "trial_001_lr_0.1_hidden_2_2", "seed": 1, "device": "cpu", "batch_size": 2,
            "epochs": 2, "dropout": 0.0, "weight_decay": 0.0, "learning_rate": 0.1,
            "hidden_sizes": [2, 2], "data": {},
            "mlflow": {"tracking_db": "mlflow-test.db", "experiment_name": "test", "registered_model_name": "taxi-demand-regressor"},
        }

    @staticmethod
    def _run_context(run_id: str) -> MagicMock:
        """Create the small MLflow context-manager shape used by the trainer."""
        context = MagicMock()
        context.__enter__.return_value = SimpleNamespace(info=SimpleNamespace(run_id=run_id))
        return context

    def test_selects_lowest_validation_mae_and_tests_once(self) -> None:
        """Ensure trial ranking and final evaluation cannot silently use test MAE per trial."""
        state_dict = DemandRegressor(len(FEATURE_NAMES), [2, 2], 0.0).state_dict()
        first = TrialResult(self.config, "first", 0.1, 2.0, 1, state_dict)
        second_config = {**self.config, "run_name": "trial_002_lr_0.01_hidden_2_2", "learning_rate": 0.01}
        second = TrialResult(second_config, "second", 0.2, 1.0, 2, state_dict)
        model_info = SimpleNamespace(model_uri="runs:/parent/model")
        with patch("src.model.train.mlflow") as mlflow_mock, \
             patch("src.model.train.MlflowClient"), \
             patch("src.model.train.load_feature_splits", return_value=self.splits), \
             patch("src.model.train.run_trial", side_effect=[first, second]), \
             patch("src.model.train.evaluate", return_value={"loss": 0.2, "mae": 1.5, "rmse": 2.0}) as evaluate_mock, \
             patch("src.model.train.register_if_better", return_value=("7", True)) as register_mock:
            mlflow_mock.start_run.return_value = self._run_context("parent")
            mlflow_mock.pytorch.log_model.return_value = model_info
            result = run_experiment([self.config, second_config])

        self.assertEqual(result["test_mae"], 1.5)
        self.assertEqual(evaluate_mock.call_count, 1)
        self.assertEqual(register_mock.call_count, 1)
        self.assertEqual(register_mock.call_args.args[1], 1.5)
        self.assertEqual(register_mock.call_args.args[2], self.splits.baseline_mae)
        self.assertIn(("best_child_run_id", "second"), [call.args for call in mlflow_mock.set_tag.call_args_list])
        preprocessor_log = next(call for call in mlflow_mock.log_dict.call_args_list if call.args[1] == "preprocessing/preprocessor.json")
        self.assertEqual(preprocessor_log.args[0], self.splits.preprocessor)

    def test_trial_restores_its_best_validation_checkpoint_without_registration(self) -> None:
        """Keep best-epoch weights even when later epochs report a different metric outcome."""
        model = torch.nn.Linear(len(FEATURE_NAMES), 1, bias=False)

        def train_with_distinct_weights(*_args) -> float:
            """Simulate epochs whose weights make restoration observable without real optimization."""
            model.weight.data.fill_(train_with_distinct_weights.calls + 1)
            train_with_distinct_weights.calls += 1
            return 0.0

        train_with_distinct_weights.calls = 0
        with patch("src.model.train.mlflow") as mlflow_mock, \
             patch("src.model.train.DemandRegressor", return_value=model), \
             patch("src.model.train.train_epoch", side_effect=train_with_distinct_weights), \
             patch("src.model.train.evaluate", side_effect=[{"loss": 0.1, "mae": 2.0, "rmse": 2.0}, {"loss": 0.2, "mae": 1.0, "rmse": 1.0}]), \
             patch("src.model.train.register_if_better") as register_mock:
            mlflow_mock.start_run.return_value = self._run_context("child")
            trial = run_trial(self.config, self.splits, torch.device("cpu"))

        self.assertEqual(trial.best_epoch, 1)
        self.assertEqual(trial.best_validation_mae, 2.0)
        self.assertTrue(torch.equal(model.weight, torch.ones_like(model.weight)))
        self.assertEqual(register_mock.call_count, 0)
