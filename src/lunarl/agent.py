from collections.abc import Callable

import numpy as np
from tinygrad import Tensor, nn

from lunarl.consts import ACTION_DIM, STATE_DIM
from lunarl.env import HIDDEN_DIM


class VanillaPolicyGradient:
    """
    https://spinningup.openai.com/en/latest/algorithms/vpg.html
    """
    ACTIONS: tuple[int, ...] = tuple(range(ACTION_DIM))
    
    def __init__(self, hidden_dim: int = HIDDEN_DIM):
        self.mlp: tuple[Callable, ...] = (
            nn.Linear(STATE_DIM, hidden_dim),
            Tensor.tanh,
            nn.Linear(hidden_dim, ACTION_DIM),
        )

    
    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        return state.sequential(self.mlp).log_softmax().gather(1, action.unsqueeze(1))
    
    def sample_action(self, state: np.ndarray) -> int:
        probabilities = (
            Tensor(state)
                .unsqueeze(0)
                .sequential(self.mlp)
                .softmax()
                .squeeze()
                .to("cpu")
                .numpy()
        )
        return int(np.random.choice(self.ACTIONS, p=probabilities))