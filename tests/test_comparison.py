import numpy as np
import pytest

import torch

from tempdrl.comparison import (
    CHARGE, DISCHARGE, IDLE, SlotProfilePolicy, agent_policy,
    circular_block_bootstrap_ci, constant_policy, evaluate_policy,
    evaluate_policy_detailed, interquartile_mean, inventory_adjusted,
    paired_difference, summarize_runs,
)
from tempdrl.config import BatteryConfig
from tempdrl.training import load_agent, train_agent

STATE_SOC_INDEX = 32 * 7  # first extra feature of the observation


def cycle_prices(days: int, amplitude: float = 40.0) -> np.ndarray:
    slot = np.arange(days * 288)
    prices = np.zeros((days * 288, 7), dtype=np.float32)
    prices[:, 0] = 50.0 + amplitude * np.sin(2 * np.pi * slot / 288)
    return prices


def test_interquartile_mean_drops_the_extremes():
    assert interquartile_mean([1, 2, 3, 4, 100]) == pytest.approx(3.0)


def test_idle_policy_earns_nothing():
    days = evaluate_policy(constant_policy(IDLE), cycle_prices(3))
    assert days.shape == (3,)
    assert np.allclose(days, 0.0)


def test_policies_share_the_initial_soc_of_every_day():
    prices = cycle_prices(4)

    def recorder(store, action):
        def policy(state, index):
            if index % 288 == 0:
                store.append(float(state[STATE_SOC_INDEX]))
            return action
        return policy

    first, second = [], []
    evaluate_policy(recorder(first, IDLE), prices)
    evaluate_policy(recorder(second, CHARGE), prices)
    assert first == second
    assert len(set(first)) > 1


def test_slot_profile_rule_beats_idle_on_a_daily_cycle():
    prices = cycle_prices(12)
    train, test = prices[:8 * 288], prices[8 * 288:]
    rule = evaluate_policy(SlotProfilePolicy(train[:, 0]), test)
    idle = evaluate_policy(constant_policy(IDLE), test)
    assert rule.shape == (4,)
    assert rule.mean() > 100.0
    assert np.allclose(idle, 0.0)


def test_slot_profile_needs_a_full_training_day():
    with pytest.raises(ValueError):
        SlotProfilePolicy(np.ones(100))


def test_paired_difference_of_a_constant_shift():
    base = np.random.default_rng(0).normal(100, 20, size=40)
    result = paired_difference(base + 1.0, base, block_size=7)
    assert result["mean_daily_difference"] == pytest.approx(1.0)
    assert result["ci95"] == pytest.approx([1.0, 1.0])
    assert result["share_of_days_a_better"] == 1.0


def test_circular_block_bootstrap_is_centred_on_the_mean():
    values = np.arange(10, dtype=float)  # 10 days, blocks of 7: end effects are large
    mean, low, high = circular_block_bootstrap_ci(values, block_size=7, seed=1)
    assert mean == pytest.approx(4.5)
    assert low < mean < high
    assert abs((low + high) / 2.0 - mean) < 0.15 * (high - low)


def test_summarize_runs_reports_totals_and_worst_run():
    daily = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0], [0.0, 0.0, 1.0]])
    summary = summarize_runs(daily)
    assert summary["run_totals"] == [6.0, 6.0, 1.0]
    assert summary["worst_run_total"] == 1.0
    assert summary["runs"] == 3


def test_train_and_evaluate_smoke():
    prices = cycle_prices(3)
    agent, scaler, returns = train_agent(
        prices, "latest", seed=0, episodes=2, steps=40, batch_size=16
    )
    assert len(returns) == 2 and np.isfinite(returns).all()
    days = evaluate_policy(agent_policy(agent), prices, scaler=scaler, max_days=1)
    assert days.shape == (1,) and np.isfinite(days).all()


def test_detailed_evaluation_matches_revenue_and_reports_energy():
    prices = cycle_prices(3)
    detail = evaluate_policy_detailed(constant_policy(IDLE), prices)
    assert np.allclose(detail["revenue"], evaluate_policy(constant_policy(IDLE), prices))
    assert np.allclose(detail["start_energy"], detail["end_energy"])  # idle holds energy
    assert (detail["start_energy"] > 0).all()


def test_selling_free_inventory_is_revenue_but_not_adjusted_revenue():
    prices = np.zeros((3 * 288, 7), dtype=np.float32)
    prices[:, 0] = 50.0
    detail = evaluate_policy_detailed(constant_policy(DISCHARGE), prices)
    assert (detail["end_energy"] < detail["start_energy"]).all()
    raw = detail["revenue"].sum()
    adjusted = inventory_adjusted(detail, price=50.0).sum()
    assert raw > 0.0                         # selling stored energy looks profitable
    assert -0.1 * raw < adjusted < 0.0       # ... but it is only the degradation cost


def test_idle_policy_has_zero_adjusted_revenue():
    detail = evaluate_policy_detailed(constant_policy(IDLE), cycle_prices(2))
    assert np.allclose(inventory_adjusted(detail, price=80.0), 0.0)


def test_agent_checkpoint_reloads_with_identical_actions(tmp_path):
    prices = cycle_prices(3)
    config = BatteryConfig(seed=1, episode_steps=40, gamma=0.999, shaping_beta=0.0)
    agent, scaler, _ = train_agent(prices, "latest", seed=1, episodes=1, steps=40,
                                   batch_size=16, config=config)
    path = tmp_path / "agent.pt"
    torch.save(agent.state_dict(), path)
    reloaded = load_agent(torch.load(path, map_location="cpu", weights_only=True), config)
    state = np.random.default_rng(0).normal(size=agent.state_dim).astype(np.float32)
    assert np.allclose(agent.select_action(state, explore=False),
                       reloaded.select_action(state, explore=False), atol=1e-6)
