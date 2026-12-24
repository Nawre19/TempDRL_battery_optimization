from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .config import BatteryConfig
from .env import JointBatteryEnv
from .sac import SACAgent


def train_agent(prices: np.ndarray, encoder: str, seed: int, episodes: int,
                steps: int = 288, batch_size: int = 256, updates: int = 1,
                config: BatteryConfig | None = None,
                on_episode: Callable[[int, float], None] | None = None):
    """Train one SAC agent and return ``(agent, scaler, episode_returns)``.

    Episode returns are revenues (shaping and penalties excluded). The scaler is the
    price standardization fitted on ``prices``; reuse it for evaluation environments.
    """
    config = config or BatteryConfig(
        seed=seed, episode_steps=steps, gamma=0.999, shaping_beta=0.0
    )
    env = JointBatteryEnv(
        prices, config=config, mode="joint", seed=seed, episode_steps=steps
    )
    agent = SACAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        seed=seed,
        gamma=config.gamma,
        encoder=encoder,
        window_size=config.window_size,
        positional=True,
        pooling="last",
        n_step=config.n_step,
        dropout=config.dropout,
    )
    episode_returns = []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        episode_return = 0.0
        for _ in range(steps):
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            # Time-limit truncation is not a terminal state: keep bootstrapping.
            agent.buffer.push(state, action, np.float32(reward), next_state,
                              np.float32(terminated),
                              episode_end=terminated or truncated)
            state = next_state
            episode_return += float(info["revenue"])
            for _ in range(updates):
                agent.update(batch_size)
            if terminated or truncated:
                break
        episode_returns.append(episode_return)
        if on_episode is not None:
            on_episode(episode, episode_return)
    return agent, env.scaler, episode_returns
