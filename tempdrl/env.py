from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import BatteryConfig
from .features import asinh_standardize


class JointBatteryEnv(gym.Env):
    """Gym environment with exact power and SoC feasibility constraints."""

    metadata = {"render_modes": []}

    def __init__(self, prices: np.ndarray, config: BatteryConfig | None = None,
                 mode: str = "joint", seed: int | None = None,
                 region: int = 0, contingency_events: np.ndarray | None = None,
                 episode_steps: int | None = None,
                 scaler: tuple[np.ndarray, np.ndarray] | None = None):
        super().__init__()
        if mode not in {"spot", "fcas", "joint"}:
            raise ValueError("mode must be spot, fcas, or joint")
        if prices.ndim != 2 or prices.shape[1] != 7:
            raise ValueError("prices must have shape (time, 7)")
        self.config = config or BatteryConfig(seed=seed or 42)
        self.prices = np.asarray(prices, dtype=np.float32)
        self.mode = mode
        self.region = region
        self.episode_steps = episode_steps or self.config.episode_steps
        self.contingency_events = (
            np.zeros((len(prices),), dtype=np.float32)
            if contingency_events is None
            else np.asarray(contingency_events, dtype=np.float32)
        )
        if scaler is None:
            _, mean, scale = asinh_standardize(self.prices)
        else:
            mean, scale = scaler
        self.scaler = (mean, scale)
        self.window = self.config.window_size
        state_dim = self.window * 7 + 8
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32
        )
        # net signed power + 5-way allocation logits: spot, FR/FL, SR/SL, DR/DL, idle
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        self.np_random = np.random.default_rng(seed)
        self.reset(seed=seed)

    def _ema(self, index: int) -> float:
        tau = self.config.potential_ema_tau
        start = max(0, index - 288)
        ema = float(self.prices[start, 0])
        for spot in self.prices[start + 1:index + 1, 0]:
            ema = tau * ema + (1.0 - tau) * float(spot)
        return ema

    def _make_action(self, action: np.ndarray) -> dict[str, float]:
        logits = np.concatenate((action[:1], action[1:]))
        allocations = np.exp(logits - logits.max())
        allocations /= allocations.sum()
        net = float(action[0])
        spot_capacity = allocations[0]
        return {
            "net_mw": net,
            "spot_fraction": spot_capacity,
            "raise_lower": allocations,
        }

    def _state(self) -> np.ndarray:
        start = max(0, self.index - self.window + 1)
        raw = np.zeros((self.window, 7), dtype=np.float32)
        available = self.prices[start:self.index + 1]
        raw[-len(available):] = available
        normalized, _, _ = asinh_standardize(raw, *self.scaler)
        ema = self._ema(self.index)
        hour = (self.index % 288) / 287.0
        soc = self.soc
        extras = np.array([
            soc, self.prices[self.index, 0],
            ema, np.sin(2 * np.pi * hour), np.cos(2 * np.pi * hour),
            self.region / 4.0, self.config.soc_min, self.config.soc_max
        ], dtype=np.float32)
        return np.concatenate((normalized.ravel(), extras))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        max_start = max(1, len(self.prices) - self.episode_steps - self.window)
        if "start" in options:
            self.start = int(options["start"])
        else:
            self.start = int(self.np_random.integers(0, max_start))
        if self.start < 0 or self.start + self.episode_steps > len(self.prices):
            raise ValueError("episode start is outside the price dataset")
        self.index = self.start
        self.soc = float(self.np_random.uniform(self.config.soc_min, self.config.soc_max))
        self.initial_soc = self.soc
        self.steps = 0
        self.last_ema = self._ema(self.index)
        return self._state(), {}

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).clip(-1.0, 1.0)
        market_logits = action[1:5]
        allocation = np.exp(market_logits - market_logits.max())
        allocation /= allocation.sum()
        spot_fraction = float(allocation[0])
        raise_fraction = float(allocation[1])
        lower_fraction = float(allocation[2])
        idle_fraction = float(allocation[3])

        c = self.config
        soc = self.soc * c.capacity_mwh
        signed_power = float(action[0]) * c.power_mw
        capacity_headroom = (c.soc_max * c.capacity_mwh - soc) / c.eta_charge
        capacity_footroom = (soc - c.soc_min * c.capacity_mwh) * c.eta_discharge
        if signed_power > 0:
            max_discharge = min(c.power_mw, capacity_footroom / c.dt_hours)
            signed_power = min(signed_power, max_discharge)
        else:
            max_charge = min(c.power_mw, capacity_headroom / c.dt_hours)
            signed_power = max(signed_power, -max_charge)
        active_power = abs(signed_power) * (1.0 - idle_fraction)
        signed_power = np.sign(signed_power) * active_power
        spot_mw = signed_power * spot_fraction

        remaining = c.power_mw - abs(spot_mw)
        raise_mw = max(0.0, raise_fraction * remaining)
        lower_mw = max(0.0, lower_fraction * remaining)
        raise_mw = min(raise_mw, capacity_footroom / c.dt_hours)
        lower_mw = min(lower_mw, capacity_headroom / c.dt_hours)

        row = self.prices[self.index]
        spot_price = float(row[0])
        fcas_raise = float(row[1] + row[3] + row[5]) / 3.0
        fcas_lower = float(row[2] + row[4] + row[6]) / 3.0
        spot_revenue = spot_mw * spot_price * c.dt_hours
        fcas_revenue = c.dt_hours * (
            raise_mw * fcas_raise + lower_mw * fcas_lower
        )
        throughput = abs(spot_mw) * c.dt_hours
        degradation = c.degradation_cost * throughput

        event = float(self.contingency_events[self.index])
        delivered = (raise_mw + lower_mw) * event * c.dt_hours
        fcas_revenue += delivered * (fcas_raise if signed_power >= 0 else fcas_lower)
        revenue = spot_revenue + fcas_revenue - degradation

        if signed_power > 0:
            soc_change = -signed_power * c.dt_hours / c.eta_discharge
        else:
            soc_change = -signed_power * c.dt_hours * c.eta_charge
        soc_new = np.clip(
            soc + soc_change,
            c.soc_min * c.capacity_mwh,
            c.soc_max * c.capacity_mwh,
        )
        terminal_soc_penalty = 0.0
        if self.steps + 1 == self.episode_steps:
            terminal_soc_penalty = c.terminal_soc_weight * c.capacity_mwh * abs(
                soc_new / c.capacity_mwh - self.initial_soc
            )

        previous_potential = self.last_ema * soc
        next_ema = c.potential_ema_tau * self.last_ema + (
            1.0 - c.potential_ema_tau
        ) * float(row[0])
        next_potential = next_ema * soc_new
        shaping = c.shaping_beta * (
            c.gamma * next_potential - previous_potential
        )
        reward = float(revenue - terminal_soc_penalty + shaping)

        self.soc = soc_new / c.capacity_mwh
        self.last_ema = next_ema
        self.index += 1
        self.steps += 1
        terminated = self.steps >= self.episode_steps or self.index >= len(self.prices)
        truncated = False
        return self._state(), reward, terminated, truncated, {
            "revenue": revenue,
            "spot_mw": spot_mw,
            "raise_mw": raise_mw,
            "lower_mw": lower_mw,
            "soc": self.soc,
        }

