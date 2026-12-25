"""Predict how far the critic's initial value will be from the rollout return."""

import torch
from torch import Tensor, nn


class Discriminator(nn.Module):
    """Use privileged simulator information to predict absolute critic error."""

    def __init__(self, robot_dim: int, env_dim: int, *, width: int = 32):
        super().__init__()
        self.robot = nn.Linear(robot_dim, width)
        self.env = nn.Linear(env_dim, width)
        self.head = nn.Sequential(
            nn.Linear(2 * width + 1, width),
            nn.ReLU(),
            nn.Linear(width, 1),
            nn.Softplus(),  # Error magnitude is nonnegative.
        )

    def forward(self, robot: Tensor, env: Tensor, initial_value: Tensor) -> Tensor:
        """Predict one error per state using its critic value, shaped [batch]."""
        robot_features = self.robot(robot).relu()
        env_features = self.env(env).relu()
        # Append one scalar V(s) to each row of robot and environment features.
        value = initial_value.detach().unsqueeze(1)
        features = torch.cat([robot_features, env_features, value], dim=1)
        return self.head(features).squeeze(-1)


def discriminator_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Fit the teacher to absolute critic errors recorded during collection."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have the same shape")
    return nn.functional.mse_loss(prediction, target.detach())
