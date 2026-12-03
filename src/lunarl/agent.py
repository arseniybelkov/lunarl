from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn

from lunarl.consts import ACTION_DIM, STATE_DIM
from lunarl.env import DEVICE


class VanillaPolicyGradient(nn.Module):
    """
    https://spinningup.openai.com/en/latest/algorithms/vpg.html
    """

    HIDDEN_DIM: int = 6
    type ActionType = int
    
    def __init__(self, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.mlp: tuple[Callable, ...] = nn.Sequential(
            nn.InstanceNorm1d(STATE_DIM),
            nn.Linear(STATE_DIM, hidden_dim, bias=True),
            # nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, ACTION_DIM),
        )

    def forward(self, state: Tensor) -> Tensor:
        return self.mlp(state)

    def sample_action(self, state: np.ndarray) -> ActionType:
        logits = self.forward(torch.from_numpy(state).to(DEVICE).unsqueeze(0))
        return torch.distributions.Categorical(logits=logits).sample().item()