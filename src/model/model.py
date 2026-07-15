"""Neural-network definition for next-hour taxi demand regression."""

import torch
from torch import nn


class DemandRegressor(nn.Module):
    """Predict demand from engineered lag and calendar features using two compact hidden layers."""

    def __init__(self, input_size: int, hidden_sizes: list[int], dropout: float) -> None:
        """Create the requested multilayer perceptron without adding task-specific abstractions."""
        super().__init__()
        first_hidden, second_hidden = hidden_sizes
        self.network = nn.Sequential(
            nn.Linear(input_size, first_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(first_hidden, second_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(second_hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return one unbounded demand prediction per feature row."""
        return self.network(features)
