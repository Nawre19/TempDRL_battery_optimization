import numpy as np
import torch

from tempdrl import BatteryConfig, JointBatteryEnv
from tempdrl.encoders import TemporalEncoder
from tempdrl.experiment import evaluate_fixed_policy
from tempdrl.splits import chronological_split, rolling_origin_slices
from tempdrl.demo import synthetic_prices
from tempdrl.sac import ReplayBuffer


def test_environment_action_is_soc_feasible():
    prices = np.ones((600, 7), dtype=np.float32) * 100
    env = JointBatteryEnv(prices, config=BatteryConfig(), mode="joint", seed=1)
    env.reset(seed=1)
    for _ in range(300):
        action = np.ones(5, dtype=np.float32)
        _, _, terminated, truncated, info = env.step(action)
        assert env.config.soc_min <= info["soc"] <= env.config.soc_max
        assert abs(info["spot_mw"]) <= env.config.power_mw
        if terminated or truncated:
            break
    assert terminated or truncated


def test_price_window_shape():
    prices = np.ones((400, 7), dtype=np.float32)
    env = JointBatteryEnv(prices)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape


def test_potential_shaping_is_configurable():
    prices = synthetic_prices(days=2, seed=7)
    config = BatteryConfig(shaping_beta=10.0, terminal_soc_weight=0.0)
    env = JointBatteryEnv(prices, config=config, episode_steps=288)
    env.reset(seed=7)
    _, shaped_reward, _, _, _ = env.step(
        np.array([0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    env.reset(seed=7)
    env.config.shaping_beta = 0.0
    _, unshaped_reward, _, _, _ = env.step(
        np.array([0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    assert shaped_reward != unshaped_reward


def test_transformer_position_can_change_pooled_output():
    encoder = TemporalEncoder(window_size=32, positional=True, pooling="last")
    window = torch.randn(2, 32, 7)
    shuffled = window.flip(dims=(1,))
    with torch.no_grad():
        original = encoder(window)
        changed = encoder(shuffled)
    assert not torch.allclose(original, changed)


def test_chronological_and_rolling_splits():
    prices = np.arange(1000).reshape(500, 2)
    train, validation, test = chronological_split(prices)
    assert train.shape[0] == 350
    assert validation.shape[0] == 75
    assert test.shape[0] == 75
    rolling = list(rolling_origin_slices(
        len(prices), train_steps=300, test_steps=100, prices=prices
    ))
    assert len(rolling) == 2
    assert rolling[0][1].shape == (100, 2)


def test_fixed_policy_runs_multiple_seeds():
    prices = synthetic_prices(days=2, seed=42)
    result = evaluate_fixed_policy(prices, [1, 2, 3], episode_steps=288)
    assert len(result["seed_totals"]) == 3
    assert result["ci95"][0] <= result["mean"] <= result["ci95"][1]


def test_n_step_replay_buffer_returns_discounted_reward():
    replay = ReplayBuffer(capacity=100, n_step=3, gamma=0.999)
    state = np.zeros(224, dtype=np.float32)
    action = np.zeros(5, dtype=np.float32)
    next_state = np.ones(224, dtype=np.float32)
    replay.push(state, action, 1.0, next_state, 0.0)
    replay.push(state, action, 2.0, next_state, 0.0)
    replay.push(state, action, 3.0, next_state, 0.0)
    _, _, reward, _, _ = replay.items[0]
    assert np.isclose(reward, 1.0 + 0.999 * 2.0 + 0.999 ** 2 * 3.0)


def test_paper_battery_parameters():
    config = BatteryConfig()
    assert config.capacity_mwh == 10.0
    assert config.power_mw == 2.0
    assert config.fcas_power_mw == 1.0
    assert config.eta_charge == 0.95
    assert config.eta_discharge == 0.95
    assert config.soc_min == 0.05
    assert config.soc_max == 0.95
    assert config.dt_hours == 5.0 / 60.0
    assert config.window_size == 32
    assert config.market_features == 7


def test_real_dataset_is_locked_to_paper_dates():
    import pandas as pd
    vic = pd.read_csv("data/nem2016/VIC_all.csv", index_col=0)
    nsw = pd.read_csv("data/nem2016/NSW_all.csv", index_col=0)
    assert len(vic) == len(nsw) == 105396
    assert list(vic.columns) == [
        "spot", "fast_raise", "fast_lower", "slow_raise",
        "slow_lower", "delayed_raise", "delayed_lower",
    ]
