# lunarl
Lunar Lander RL experiments.  
This repo contains (or will contain at some point) a number of RL methods for solving Lunar Lander problem.

# TODO
- [ ] Random spawn point for the lander.  
- [ ] Train in wind  
- [ ] Use RGB images of an environment instead of gym state.  
- [ ] Move from pytorch to tynigrad (WIP in `tinygrad` branch) (???)


## Train a model
```bash
DIM=32 uv run --locked train --epochs 8192 --plot-reward --progress --tag myagent
```

## Load an agent to play the game
```bash
DIM=32 uv run --locked play --ckpt ./.artifacts/vpo.pth --render-mode human
```
Or use any other `DIM` and `ckpt`. One can also set a custom device e.g. `DEVICE=cuda`.

## Some math has never harmed anyone
I keep some math notes about some implementations in [theory.pdf](./theory/theory.pdf). 


## References
1. https://gymnasium.farama.org/
2. https://spinningup.openai.com/
3. [Reinforcement Learning: An Introduction (2nd ed.) by Sutton, R. S., & Barto, A. G](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)
4. [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347)
5. [Reinforcement Learning: An Overview by Kevin Murphy](https://arxiv.org/abs/2412.05265)