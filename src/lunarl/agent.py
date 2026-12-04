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
            nn.BatchNorm1d(STATE_DIM, affine=True),
            nn.Linear(STATE_DIM, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim, affine=True),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, ACTION_DIM),
        )

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        return torch.distributions.Categorical(logits=self.mlp(state)).log_prob(action)

    @torch.no_grad()
    def sample_action(self, state: np.ndarray) -> ActionType:
        logits = self.mlp(torch.from_numpy(state).to(DEVICE).unsqueeze(0))
        return torch.distributions.Categorical(logits=logits).sample().item()