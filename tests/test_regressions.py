"""Regression tests for the environment accounting and the SAC training loop."""

import math

import numpy as np
import pytest
import torch

from tempdrl import BatteryConfig, JointBatteryEnv
from tempdrl.sac import ReplayBuffer, SACAgent

WINDOW_STATE_DIM = 32 * 7 + 8


def make_env(prices=None, config=None, mode="joint", events=None,
             episode_steps=288):
    if prices is None:
        prices = np.full((800, 7), 100.0, dtype=np.float32)
    env = JointBatteryEnv(
        prices, config=config or BatteryConfig(), mode=mode, seed=3,
        contingency_events=events, episode_steps=episode_steps,
    )
    env.reset(seed=3, options={"start": 40})
    return env


# ----------------------------------------------------------------- environment
def test_soc_and_revenue_follow_the_energy_that_is_traded():
    rng = np.random.default_rng(0)
    prices = rng.normal(80, 30, size=(800, 7)).astype(np.float32)
    events = (rng.random((800, 2)) < 0.2).astype(np.float32)
    env = make_env(prices, events=events)
    c = env.config
    dt = c.dt_hours
    for _ in range(250):
        index = env.index
        before = env.soc * c.capacity_mwh
        action = rng.uniform(-1, 1, size=5).astype(np.float32)
        _, reward, _, truncated, info = env.step(action)

        spot = info["spot_mw"]
        raise_event, lower_event = events[index]
        delivered = info["raise_mw"] * raise_event * dt
        absorbed = info["lower_mw"] * lower_event * dt
        expected = before - (
            spot * dt / c.eta_discharge if spot >= 0 else spot * dt * c.eta_charge
        )
        expected += -delivered / c.eta_discharge + absorbed * c.eta_charge
        assert env.soc * c.capacity_mwh == pytest.approx(expected, abs=1e-6)

        row = prices[index]
        raise_price = float(row[1] + row[3] + row[5]) / 3.0
        lower_price = float(row[2] + row[4] + row[6]) / 3.0
        expected_revenue = (
            spot * float(row[0]) * dt
            + dt * (info["raise_mw"] * raise_price + info["lower_mw"] * lower_price)
            + (delivered - absorbed) * float(row[0])
            - c.degradation_cost * (abs(spot) * dt + delivered + absorbed)
        )
        assert info["revenue"] == pytest.approx(expected_revenue, abs=1e-6)
        assert reward == pytest.approx(info["revenue"])
        if truncated:
            break


def test_charging_with_a_small_spot_share_does_not_store_free_energy():
    env = make_env()
    env.soc = 0.3
    before = env.soc * env.config.capacity_mwh
    action = np.array([-1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    _, _, _, _, info = env.step(action)
    stored = env.soc * env.config.capacity_mwh - before
    bought = -info["spot_mw"] * env.config.dt_hours
    assert stored == pytest.approx(bought * env.config.eta_charge, abs=1e-9)


def test_allocation_can_commit_all_power_to_one_market():
    env = make_env()
    env.soc = 0.5
    action = np.array([1.0, 1.0, -1.0, -1.0, -1.0], dtype=np.float32)
    _, _, _, _, info = env.step(action)
    assert info["allocation"][0] > 0.999
    assert info["spot_mw"] == pytest.approx(env.config.power_mw, rel=1e-3)


def test_fcas_enablement_respects_the_fcas_power_limit():
    env = make_env()
    env.soc = 0.5
    action = np.array([0.0, -1.0, 1.0, -1.0, -1.0], dtype=np.float32)
    _, _, _, _, info = env.step(action)
    assert info["raise_mw"] == pytest.approx(env.config.fcas_power_mw)


def test_time_limit_is_truncation_not_termination():
    env = make_env(episode_steps=20)
    for step in range(20):
        _, _, terminated, truncated, _ = env.step(np.zeros(5, dtype=np.float32))
        assert not terminated
        assert truncated == (step == 19)


def test_mode_restricts_the_markets():
    action = np.array([1.0, 1.0, 1.0, 1.0, -1.0], dtype=np.float32)
    spot_env = make_env(mode="spot")
    spot_env.soc = 0.5
    _, _, _, _, info = spot_env.step(action)
    assert info["raise_mw"] == 0.0 and info["lower_mw"] == 0.0
    assert info["spot_mw"] > 0.0

    fcas_env = make_env(mode="fcas")
    fcas_env.soc = 0.5
    _, _, _, _, info = fcas_env.step(action)
    assert info["spot_mw"] == 0.0
    assert info["raise_mw"] > 0.0


def test_state_features_stay_scaled_during_price_spikes():
    rng = np.random.default_rng(1)
    prices = rng.normal(80, 20, size=(800, 7)).astype(np.float32)
    prices[50, 0] = 14000.0
    env = make_env(prices)
    for _ in range(20):
        obs, *_ = env.step(np.zeros(5, dtype=np.float32))
        assert np.abs(obs).max() < 30.0


def test_contingency_events_need_raise_and_lower_flags():
    prices = np.ones((400, 7), dtype=np.float32)
    with pytest.raises(ValueError):
        JointBatteryEnv(prices, contingency_events=np.zeros(400))


def test_shaping_uses_the_state_ema_and_telescopes():
    rng = np.random.default_rng(2)
    prices = rng.normal(80, 30, size=(800, 7)).astype(np.float32)
    config = BatteryConfig(gamma=1.0, shaping_beta=2.0)
    env = make_env(prices, config=config)
    tau = config.potential_ema_tau
    ema = [float(prices[0, 0])]
    for price in prices[1:, 0]:
        ema.append(tau * ema[-1] + (1.0 - tau) * float(price))
    start_index = env.index
    start_energy = env.soc * config.capacity_mwh
    shaping_total = 0.0
    for _ in range(60):
        _, reward, _, _, info = env.step(rng.uniform(-1, 1, 5).astype(np.float32))
        shaping_total += reward - info["revenue"]
    end_energy = env.soc * config.capacity_mwh
    expected = 2.0 * (ema[env.index] * end_energy - ema[start_index] * start_energy)
    assert shaping_total == pytest.approx(expected, rel=1e-6, abs=1e-6)


# ---------------------------------------------------------------- replay buffer
def test_replay_flushes_the_episode_tail_and_stores_the_bootstrap_discount():
    gamma = 0.9
    state = np.zeros(4, dtype=np.float32)
    action = np.zeros(2, dtype=np.float32)

    truncated_buffer = ReplayBuffer(capacity=100, n_step=3, gamma=gamma)
    for k in range(5):
        truncated_buffer.push(
            state + k, action, float(k + 1), state + k + 1, 0.0, episode_end=(k == 4)
        )
    assert len(truncated_buffer) == 5
    assert truncated_buffer.discounts == pytest.approx(
        [gamma ** 3] * 3 + [gamma ** 2, gamma]
    )
    rewards = [item[2] for item in truncated_buffer.items]
    assert rewards[0] == pytest.approx(1 + gamma * 2 + gamma ** 2 * 3)
    assert rewards[3] == pytest.approx(4 + gamma * 5)
    assert rewards[4] == pytest.approx(5)
    assert [item[4] for item in truncated_buffer.items] == [0.0] * 5

    terminal_buffer = ReplayBuffer(capacity=100, n_step=3, gamma=gamma)
    for k in range(5):
        last = k == 4
        terminal_buffer.push(
            state + k, action, float(k + 1), state + k + 1, float(last)
        )
    assert [item[4] for item in terminal_buffer.items] == [0.0, 0.0, 1.0, 1.0, 1.0]


# -------------------------------------------------------------------- SAC agent
def test_actor_follows_the_critic_gradient():
    rng = np.random.default_rng(0)
    agent = SACAgent(
        state_dim=4, action_dim=2, seed=0, gamma=0.0, lr=1e-3,
        encoder="flat", n_step=1,
    )
    agent.log_alpha.data.fill_(math.log(0.01))
    for _ in range(512):
        state = rng.normal(size=4).astype(np.float32)
        action = rng.uniform(-1, 1, size=2).astype(np.float32)
        agent.buffer.push(state, action, float(action[0]), state, 0.0)
    for _ in range(600):
        agent.update(batch_size=128)
    probes = rng.normal(size=(30, 4)).astype(np.float32)
    mean_action = np.mean([
        agent.select_action(probe, explore=False)[0] for probe in probes
    ])
    assert mean_action > 0.5


def test_transformer_encoder_is_trained_by_the_critic_loss():
    rng = np.random.default_rng(0)
    agent = SACAgent(
        state_dim=WINDOW_STATE_DIM, action_dim=5, seed=0,
        encoder="transformer", n_step=1, dropout=0.0,
    )
    for _ in range(80):
        state = rng.normal(size=WINDOW_STATE_DIM).astype(np.float32)
        action = rng.uniform(-1, 1, size=5).astype(np.float32)
        agent.buffer.push(
            state, action, float(rng.normal()),
            rng.normal(size=WINDOW_STATE_DIM).astype(np.float32), 0.0,
        )
    before = [p.detach().clone() for p in agent.feature_encoder.parameters()]
    agent.update(batch_size=32)
    after = list(agent.feature_encoder.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


def test_checkpoint_round_trip_restores_the_encoder(tmp_path):
    rng = np.random.default_rng(0)
    first = SACAgent(WINDOW_STATE_DIM, 5, seed=0, encoder="transformer", n_step=1)
    second = SACAgent(WINDOW_STATE_DIM, 5, seed=1, encoder="transformer", n_step=1)
    state = rng.normal(size=WINDOW_STATE_DIM).astype(np.float32)
    assert not np.allclose(
        first.select_action(state, explore=False),
        second.select_action(state, explore=False),
    )
    path = tmp_path / "agent.pt"
    torch.save(first.state_dict(), path)
    second.load_state_dict(torch.load(path, weights_only=True))
    np.testing.assert_allclose(
        first.select_action(state, explore=False),
        second.select_action(state, explore=False),
        atol=1e-6,
    )


def test_latest_encoder_only_sees_the_latest_price_vector():
    rng = np.random.default_rng(0)
    agent = SACAgent(WINDOW_STATE_DIM, 5, seed=0, encoder="latest", n_step=1)
    state = rng.normal(size=WINDOW_STATE_DIM).astype(np.float32)
    older_prices_changed = state.copy()
    older_prices_changed[:31 * 7] += 5.0
    np.testing.assert_allclose(
        agent.select_action(state, explore=False),
        agent.select_action(older_prices_changed, explore=False),
        atol=1e-6,
    )
