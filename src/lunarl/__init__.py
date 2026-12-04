import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from lunarl.agent import VanillaPolicyGradient
from lunarl.env import DEVICE


def train_agent(
    render_mode: str | None = None, gravity: float = -10.0,
    plot_reward: bool = False, epochs: int = 1000, savefig: bool = False,
    progress: bool = False
) -> None:
    env = gym.make(
        "LunarLander-v3", continuous=False, gravity=gravity,
        enable_wind=False, wind_power=15.0, turbulence_power=1.5, render_mode=render_mode
    )

    agent = VanillaPolicyGradient().to(DEVICE)
    optim = torch.optim.Adam(agent.parameters())

    average_reward_history: list[float] = []
    loss_history: list[float] = []

    n_epochs = epochs
    plot_step = max(n_epochs // 10, 10)
    epochs = tqdm(range(n_epochs)) if progress else range(n_epochs)

    for epoch in epochs:
        observation, _ = env.reset()
        done = False

        reward_history: list[float] = []
        total_reward: list[float] = []
        # logits_batch: list[torch.Tensor] = []
        trajectory: list[int] = []
        states: list = []

        optim.zero_grad()

        while not done:
            # logits = agent.forward(torch.from_numpy(observation).to(DEVICE).unsqueeze(0))
            # action = torch.distributions.Categorical(logits=logits).sample().item()\

            agent.eval()
            action = agent.sample_action(observation)
            observation, reward, terminated, truncated, _ = env.step(action)

            agent.train()

            done = terminated or truncated            
            reward_history.append(reward)
            total_reward += reward
            trajectory.append(action)
            states.append(observation)
            # logits_batch.append(logits)
        
        # print(torch.cat(logits_batch).to(DEVICE).log_softmax(dim=1).neg().shape)
        # print(torch.from_numpy(np.stack(reward_history)).to(DEVICE).shape)

        trajectory = torch.Tensor(trajectory).to(DEVICE)
        states = torch.Tensor(np.stack(states)).to(DEVICE)
        reward_history = torch.Tensor(reward_history).to(DEVICE)
        average_reward_history.append(reward_history.mean().item())

        logits = agent.forward(states, trajectory)

        loss = logits.neg().mul(reward_history.unsqueeze(1)).mean()

        loss.backward()
        optim.step()
        loss_history.append(loss.item())
        # print(f"{epoch=} loss={loss_history[-1]}")

        if plot_reward and epoch % plot_step == 0:
            plot_results(loss_history, average_reward_history, epoch + 1, True)


    if plot_reward:
        plot_results(loss_history, average_reward_history, n_epochs, savefig)
    torch.save(agent.state_dict(), ".artifacts/vpo.pth")


def run_agent(render_mode: str, ckpt: Path, gravity: float):
    agent = VanillaPolicyGradient()
    agent.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    agent.eval()

    env = gym.make(
        "LunarLander-v3", continuous=False, gravity=gravity,
        enable_wind=False, wind_power=15.0, turbulence_power=1.5, render_mode=render_mode
    )

    observation, _ = env.reset()
    done = False

    while not done:
        action = agent.sample_action(observation)
        observation, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    env.close()


def plot_results(loss_history: list, average_reward_history: list, n_epochs: int, savefig: bool):
    assert len(loss_history) == len(average_reward_history)
    plt.plot(loss_history, label="loss")
    plt.plot(average_reward_history, label="reward")
    plt.title(f"{n_epochs=}")
    plt.legend()
    if savefig:
        plt.savefig(".artifacts/reward.png")
    else:
        plt.show()


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-mode", choices=("human", "rgb_array"), default=None, type=str)
    parser.add_argument("--gravity", "-g", default=-10.0, type=float)
    parser.add_argument("--plot-reward", action="store_true")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--savefig", action="store_true")
    parser.add_argument("--progress", action="store_true")

    args = parser.parse_args()

    train_agent(**vars(args))


def play():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-mode", choices=("human", "rgb_array"), default=None, type=str)
    parser.add_argument("--gravity", "-g", default=-10.0, type=float)
    parser.add_argument("--ckpt", "-c", type=str, default=None)
    args = parser.parse_args()

    run_agent(**vars(args))