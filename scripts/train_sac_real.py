from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tempdrl.config import BatteryConfig
from tempdrl.env import JointBatteryEnv
from tempdrl.sac import SACAgent
from tempdrl.data import reindex_contiguous_prices


COLUMNS = ["spot", "fast_raise", "fast_lower", "slow_raise",
           "slow_lower", "delayed_raise", "delayed_lower"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="VIC")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps", type=int, default=288)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--encoder", default="transformer",
                        choices=["transformer", "mlp", "latest", "flat"])
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()

    train = pd.read_parquet(
        Path("data/nem2016") / f"{args.region}_train.parquet"
    ).rename(columns={
        "RRP": "spot",
        "RAISE6SECRRP": "fast_raise",
        "LOWER6SECRRP": "fast_lower",
        "RAISE60SECRRP": "slow_raise",
        "LOWER60SECRRP": "slow_lower",
        "RAISE5MINRRP": "delayed_raise",
        "LOWER5MINRRP": "delayed_lower",
    })
    contiguous, audit = reindex_contiguous_prices(
        train[COLUMNS], method="time"
    )
    values = contiguous.to_numpy(dtype=np.float32)
    config = BatteryConfig(seed=args.seed, episode_steps=args.steps,
                           gamma=0.999, shaping_beta=0.0)
    env = JointBatteryEnv(
        values, config=config, mode="joint", seed=args.seed,
        episode_steps=args.steps,
    )
    agent = SACAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        seed=args.seed,
        gamma=config.gamma,
        encoder=args.encoder,
        window_size=config.window_size,
        positional=True,
        pooling="last",
        n_step=config.n_step,
        dropout=config.dropout,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / f"sac_{args.encoder}_{args.region}_seed_{args.seed}.pt"
    episode_returns = []

    for episode in range(args.episodes):
        state, _ = env.reset(seed=args.seed + episode)
        episode_return = 0.0
        for _ in range(args.steps):
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            # Time-limit truncation is not a terminal state: keep bootstrapping.
            agent.buffer.push(state, action, np.float32(reward), next_state,
                              np.float32(terminated),
                              episode_end=terminated or truncated)
            state = next_state
            episode_return += float(info["revenue"])
            for _ in range(args.updates):
                agent.update(args.batch_size)
            if terminated or truncated:
                break
        episode_returns.append(episode_return)
        if (episode + 1) % 10 == 0:
            torch.save(agent.state_dict(), checkpoint)
    torch.save(agent.state_dict(), checkpoint)

    output = {
        "region": args.region,
        "encoder": args.encoder,
        "seed": args.seed,
        "episodes": args.episodes,
        "episode_returns": episode_returns,
        "mean_last_10": float(np.mean(episode_returns[-10:])),
    }
    (args.output / f"sac_{args.encoder}_{args.region}_seed_{args.seed}.json").write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
