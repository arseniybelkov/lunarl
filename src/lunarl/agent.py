from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import log_softmax, softmax

from lunarl.consts import ACTION_DIM, STATE_DIM
from lunarl.env import DEVICE, HIDDEN_DIM


class VanillaPolicyGradient(nn.Module):
    """
    https://spinningup.openai.com/en/latest/algorithms/vpg.html
    """
    ACTIONS: tuple[int, ...] = tuple(range(ACTION_DIM))    
    def __init__(self, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.mlp: tuple[Callable, ...] = nn.Sequential(
            nn.Linear(STATE_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, ACTION_DIM),
        )

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        return log_softmax(self.mlp(state), dim=1).gather(1, action.unsqueeze(-1))

    @torch.no_grad()
    def sample_action(self, state: np.ndarray) -> int:
        probabilities = softmax(
            self.mlp(torch.from_numpy(state).to(DEVICE).unsqueeze(0)),
            dim=1
        ).squeeze().to("cpu").numpy()
        return int(np.random.choice(self.ACTIONS, p=probabilities))