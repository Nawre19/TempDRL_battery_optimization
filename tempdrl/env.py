from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import BatteryConfig
from .features import asinh_standardize

# Order of the four market logits stored in action[1:5].
MARKETS = ("spot", "raise", "lower", "idle")


def _ema_series(values: np.ndarray, tau: float) -> np.ndarray:
    """Causal exponential moving average of a 1-D series (ema[0] = values[0])."""
    series = values.astype(np.float64).tolist()
    out = [series[0]]
    for value in series[1:]:
        out.append(tau * out[-1] + (1.0 - tau) * value)
    return np.asarray(out, dtype=np.float64)


class JointBatteryEnv(gym.Env):
    """Battery bidding environment with exact energy and SoC accounting.

    Action (5 values in [-1, 1]):
      action[0]   net power command (+ discharge, - charge), scaled by power_mw;
      action[1:5] logits of the market allocation (spot, FCAS raise, FCAS lower, idle).

    Accounting rules:
      * only energy traded on the spot market moves the SoC, and every MWh that
        crosses the meter is settled at the spot price;
      * FCAS enablement earns price x enabled MW x dt and is energy neutral, except
        in intervals flagged by ``contingency_events`` (shape (time, 2): raise and
        lower flags), where the enabled capacity is delivered and settled at spot;
      * each FCAS direction is capped by ``fcas_power_mw`` and by the energy room.

    Episodes always end by truncation (there is no terminal state), so agents must
    bootstrap through the last step.
    """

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
        if contingency_events is None:
            self.contingency_events = np.zeros((len(prices), 2), dtype=np.float32)
        else:
            events = np.asarray(contingency_events, dtype=np.float32)
            if events.shape != (len(prices), 2):
                raise ValueError(
                    "contingency_events must have shape (time, 2): "
                    "raise and lower flags"
                )
            self.contingency_events = events
        if scaler is None:
            _, mean, scale = asinh_standardize(self.prices)
        else:
            mean, scale = scaler
        self.scaler = (mean, scale)
        self._ema = _ema_series(self.prices[:, 0], self.config.potential_ema_tau)
        self._market_mask = np.array([
            mode != "fcas",   # spot
            mode != "spot",   # raise
            mode != "spot",   # lower
            True,             # idle
        ])
        self.window = self.config.window_size
        state_dim = self.window * 7 + 8
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32
        )
        # net signed power + 4 market-allocation logits (spot, raise, lower, idle)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        self.np_random = np.random.default_rng(seed)
        self.reset(seed=seed)

    def _scale_price(self, value: float) -> float:
        mean, scale = self.scaler
        return float((np.arcsinh(value) - mean[0]) / scale[0])

    def _allocation(self, logits: np.ndarray) -> np.ndarray:
        scaled = np.asarray(logits, dtype=np.float64) * self.config.allocation_logit_scale
        scaled = np.where(self._market_mask, scaled, -np.inf)
        weights = np.exp(scaled - scaled.max())
        return weights / weights.sum()

    def _state(self) -> np.ndarray:
        index = min(self.index, len(self.prices) - 1)
        start = max(0, index - self.window + 1)
        raw = np.zeros((self.window, 7), dtype=np.float32)
        available = self.prices[start:index + 1]
        raw[-len(available):] = available
        normalized, _, _ = asinh_standardize(raw, *self.scaler)
        hour = (index % 288) / 288.0
        extras = np.array([
            self.soc,
            self._scale_price(float(self.prices[index, 0])),
            self._scale_price(float(self._ema[index])),
            np.sin(2 * np.pi * hour), np.cos(2 * np.pi * hour),
            self.region / 4.0, self.config.soc_min, self.config.soc_max,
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
        return self._state(), {}

    def step(self, action: np.ndarray):
        c = self.config
        dt = c.dt_hours
        action = np.asarray(action, dtype=np.float32).clip(-1.0, 1.0)
        allocation = self._allocation(action[1:5])
        spot_fraction, raise_fraction, lower_fraction, _ = (float(x) for x in allocation)

        index = min(self.index, len(self.prices) - 1)
        energy = self.soc * c.capacity_mwh
        e_min = c.soc_min * c.capacity_mwh
        e_max = c.soc_max * c.capacity_mwh

        # Spot: the SoC only moves with the energy that is traded (and paid for).
        spot_mw = float(action[0]) * c.power_mw * spot_fraction
        max_discharge = max(0.0, min(c.power_mw, (energy - e_min) * c.eta_discharge / dt))
        max_charge = max(0.0, min(c.power_mw, (e_max - energy) / (c.eta_charge * dt)))
        spot_mw = float(np.clip(spot_mw, -max_charge, max_discharge))
        if spot_mw >= 0.0:
            energy_after_spot = energy - spot_mw * dt / c.eta_discharge
        else:
            energy_after_spot = energy - spot_mw * dt * c.eta_charge

        # FCAS: capacity left after spot, capped by the FCAS limit and the energy room.
        remaining = max(0.0, c.power_mw - abs(spot_mw))
        raise_room = max(0.0, (energy_after_spot - e_min) * c.eta_discharge / dt)
        lower_room = max(0.0, (e_max - energy_after_spot) / (c.eta_charge * dt))
        raise_mw = min(raise_fraction * remaining, c.fcas_power_mw, raise_room)
        lower_mw = min(lower_fraction * remaining, c.fcas_power_mw, lower_room)

        row = self.prices[index]
        spot_price = float(row[0])
        raise_price = float(row[1] + row[3] + row[5]) / 3.0
        lower_price = float(row[2] + row[4] + row[6]) / 3.0
        spot_revenue = spot_mw * spot_price * dt
        fcas_revenue = dt * (raise_mw * raise_price + lower_mw * lower_price)

        # Contingency delivery: energy crossing the meter is settled at spot.
        raise_event, lower_event = (float(v) for v in self.contingency_events[index])
        delivered_mwh = raise_mw * raise_event * dt
        absorbed_mwh = lower_mw * lower_event * dt
        energy_new = (
            energy_after_spot
            - delivered_mwh / c.eta_discharge
            + absorbed_mwh * c.eta_charge
        )
        energy_new = float(np.clip(energy_new, e_min, e_max))
        event_revenue = (delivered_mwh - absorbed_mwh) * spot_price

        throughput = abs(spot_mw) * dt + delivered_mwh + absorbed_mwh
        degradation = c.degradation_cost * throughput
        revenue = spot_revenue + fcas_revenue + event_revenue - degradation

        terminal_soc_penalty = 0.0
        if self.steps + 1 == self.episode_steps:
            terminal_soc_penalty = c.terminal_soc_weight * c.capacity_mwh * abs(
                energy_new / c.capacity_mwh - self.initial_soc
            )

        # Potential-based shaping: Phi(s) = EMA(spot) at the state's time x stored energy.
        ema_now = float(self._ema[index])
        ema_next = float(self._ema[min(index + 1, len(self.prices) - 1)])
        shaping = c.shaping_beta * (c.gamma * ema_next * energy_new - ema_now * energy)
        reward = float(revenue - terminal_soc_penalty + shaping)

        self.soc = energy_new / c.capacity_mwh
        self.index += 1
        self.steps += 1
        terminated = False
        truncated = self.steps >= self.episode_steps or self.index >= len(self.prices)
        return self._state(), reward, terminated, truncated, {
            "revenue": revenue,
            "spot_revenue": spot_revenue,
            "fcas_revenue": fcas_revenue,
            "spot_mw": spot_mw,
            "raise_mw": raise_mw,
            "lower_mw": lower_mw,
            "allocation": allocation,
            "soc": self.soc,
        }
