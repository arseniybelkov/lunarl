import argparse

import gymnasium as gym
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from lunarl.agent import VanillaPolicyGradient
from lunarl.env import DEVICE


def run(
    render_mode: str | None = None, gravity: float = -10.0,
    plot_reward: bool = False, epochs: int = 1000, savefig: bool = False,
    progress: bool = False
) -> None:
    env = gym.make(
        "LunarLander-v3", continuous=False, gravity=gravity,
        enable_wind=False, wind_power=15.0, turbulence_power=1.5, render_mode=render_mode
    )

    agent = VanillaPolicyGradient().to(DEVICE)
    optim = torch.optim.SGD(agent.parameters())

    average_reward_history: list[float] = []
    loss_history: list[float] = []

    n_epochs = epochs
    epochs = tqdm(range(n_epochs)) if progress else range(n_epochs)

    for _ in epochs:
        observation, _ = env.reset()
        done = False

        reward_history: list[float] = []
        action_history: list[float] = []
        total_reward: list[float] = []
        logits_batch: list[torch.Tensor] = []

        optim.zero_grad()

        while not done:
            logits = agent.forward(torch.from_numpy(observation).to(DEVICE).unsqueeze(0))
            action = torch.distributions.Categorical(logits=logits).sample().item()

            observation, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated            
            reward_history.append(reward)
            total_reward += reward
            action_history.append(action)
            logits_batch.append(logits)
        
        # print(torch.cat(logits_batch).to(DEVICE).log_softmax(dim=1).neg().shape)
        # print(torch.from_numpy(np.stack(reward_history)).to(DEVICE).shape)
        reward_history = torch.Tensor(reward_history).to(DEVICE)
        average_reward_history.append(reward_history.mean().item())

        loss = torch.mean(
            torch.cat(logits_batch).to(DEVICE).log_softmax(dim=1).neg()
            *
            reward_history.unsqueeze(1)
        )

        loss.backward()
        optim.step()
        loss_history.append(loss.item())


    torch.save(agent.state_dict(), ".artifacts/vpo.pth")

    if plot_reward:

        assert len(loss_history) == len(average_reward_history)

        plt.plot(loss_history, label="loss")
        plt.plot(average_reward_history, label="reward")
        plt.title(f"{n_epochs=}")
        plt.legend()
        if savefig:
            plt.savefig(".artifacts/reward.png")
        else:
            plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-mode", choices=("human", "rgb_array"), default=None, type=str)
    parser.add_argument("--gravity", "-g", default=-10.0, type=float)
    parser.add_argument("--plot-reward", action="store_true")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--savefig", action="store_true")
    parser.add_argument("--progress", action="store_true")

    args = parser.parse_args()

    run(**vars(args))