import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import tinygrad
from tinygrad import Context, Tensor, TinyJit
from tinygrad.nn.state import get_state_dict, load_state_dict, safe_load, safe_save
from tqdm import tqdm

from lunarl.agent import VanillaPolicyGradient
from lunarl.env import ARTIFACTS, HIDDEN_DIM
from lunarl.utils import fix_seed


def train_agent(
    render_mode: str | None = None, gravity: float = -10.0,
    plot_reward: bool = False, epochs: int = 1000, savefig: bool = False,
    progress: bool = False, tag: str | None = None, enable_wind: bool = False,
) -> None:

    fix_seed()
    ARTIFACTS.mkdir(exist_ok=True, parents=True)

    env = gym.make(
        "LunarLander-v3", continuous=False, gravity=gravity,
        enable_wind=enable_wind, wind_power=15.0, turbulence_power=1.5, render_mode=render_mode
    )

    ckpt_tag = f"_{tag}" if tag else ""

    agent = VanillaPolicyGradient(HIDDEN_DIM)
    optim = tinygrad.nn.optim.Adam(tinygrad.nn.state.get_parameters(agent))

    reward_history: list[float] = []
    loss_history: list[float] = []

    n_epochs = epochs
    plot_step = max(n_epochs // 10, 10)
    epochs = tqdm(range(n_epochs)) if progress else range(n_epochs)

    for epoch in epochs:
        observation, _ = env.reset()
        done = False

        total_reward: float = 0
        trajectory: list[int] = []
        states: list[np.ndarray] = []

        optim.zero_grad()

        while not done:
            action = agent.sample_action(observation)
            states.append(observation)
            observation, reward, terminated, truncated, _ = env.step(action)

            total_reward += reward
            trajectory.append(action)
            done = terminated or truncated            

        trajectory = Tensor(trajectory)
        states = Tensor(np.stack(states))
        reward_history.append(total_reward)

        with Context(TRAINING=1):
            loss = train_step(agent, states, trajectory, total_reward, optim)
        loss_history.append(loss.item())

        if plot_reward and epoch % plot_step == 0:
            plot_results(
                loss_history, reward_history, epoch, True,
                ARTIFACTS.joinpath("reward" + ckpt_tag).with_suffix(".png")
            )

    if plot_reward:
        plot_results(
            loss_history, reward_history, n_epochs, savefig,
            ARTIFACTS.joinpath("reward" + ckpt_tag).with_suffix(".png")
        )

    ckpt_path = ARTIFACTS.joinpath("vpo" + ckpt_tag).with_suffix(".safetensors")
    safe_save(get_state_dict(agent), ckpt_path)


# @TinyJit
def train_step(agent: VanillaPolicyGradient, states: Tensor, trajectory: Tensor, total_reward: float, optim):
    logits = agent.forward(states, trajectory)
    loss = logits.mul(total_reward).mean().neg().backward().realize()
    optim.step()
    return loss


def plot_results(loss_history: list, average_reward_history: list, n_epochs: int, savefig: bool, path: Path):
    assert len(loss_history) == len(average_reward_history)
    plt.plot(loss_history, label="loss")
    plt.plot(average_reward_history, label="reward")
    plt.title(f"{n_epochs=}")
    plt.legend()
    if savefig:
        plt.savefig(path)
    else:
        plt.show()
    plt.close()


def run_agent(render_mode: str, ckpt: Path, gravity: float, enable_wind: bool, wind_power: float):
    agent = VanillaPolicyGradient(HIDDEN_DIM)
    load_state_dict(agent, safe_load(ckpt))

    env = gym.make(
        "LunarLander-v3", continuous=False, gravity=gravity,
        enable_wind=enable_wind, wind_power=wind_power, turbulence_power=1.5, render_mode=render_mode
    )

    observation, _ = env.reset()
    done = False

    while not done:
        action = agent.sample_action(observation)
        observation, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    env.close()


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-mode", choices=("human", "rgb_array"), default=None, type=str)
    parser.add_argument("--gravity", "-g", default=-10.0, type=float)
    parser.add_argument("--plot-reward", action="store_true")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--enable-wind", action="store_true")
    parser.add_argument("--savefig", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--tag", type=str, default=None)

    args = parser.parse_args()

    train_agent(**vars(args))


def play():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-mode", choices=("human", "rgb_array"), default=None, type=str)
    parser.add_argument("--gravity", "-g", default=-10.0, type=float)
    parser.add_argument("--enable-wind", action="store_true")
    parser.add_argument("--wind-power", type=float, default=15.0)
    parser.add_argument("--ckpt", "-c", type=str, default=None)
    args = parser.parse_args()

    run_agent(**vars(args))