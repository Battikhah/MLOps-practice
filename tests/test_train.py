"""Verify that the YAML experiment grid creates independent training trials."""

from pathlib import Path
from itertools import product
from unittest import TestCase

import yaml

from src.model.train import load_trial_configs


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
            {f"trial-{number}" for number in range(1, len(expected_combinations) + 1)},
        )
        self.assertEqual(
            {tuple((name, str(trial[name])) for name in parameters) for trial in trials},
            {
                tuple((name, str(value)) for name, value in zip(parameters, combination))
                for combination in expected_combinations
            },
        )
