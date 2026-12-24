#!/usr/bin/env bash
# Apply the TempDRL fixes. Run from the repository root:
#   bash apply_tempdrl_fixes.sh
# Review with `git diff`; revert with `git checkout -- .` (new files: delete them).
set -euo pipefail
if [ ! -f tempdrl/env.py ] || [ ! -f tempdrl/sac.py ]; then
  echo 'Run this script from the repository root.' >&2
  exit 1
fi
mkdir -p tests scripts

cat > tempdrl/config.py <<'TEMPDRL_EOF'
from dataclasses import dataclass, field


@dataclass
class BatteryConfig:
    capacity_mwh: float = 10.0
    power_mw: float = 2.0
    fcas_power_mw: float = 1.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc_min: float = 0.05
    soc_max: float = 0.95
    dt_hours: float = 5.0 / 60.0
    episode_steps: int = 288
    window_size: int = 32
    market_features: int = 7
    degradation_cost: float = 1.0
    gamma: float = 0.999
    potential_ema_tau: float = 0.9
    seed: int = 42
    n_step: int = 5
    shaping_beta: float = 0.0
    terminal_soc_weight: float = 0.0
    dropout: float = 0.1
    # Market logits are multiplied by this factor before the softmax so that the
    # allocation can reach the corners of the simplex (tanh outputs lie in [-1, 1]).
    allocation_logit_scale: float = 5.0
    region_names: tuple[str, ...] = field(
        default_factory=lambda: ("VIC", "NSW", "QLD", "SA", "TAS")
    )

TEMPDRL_EOF

cat > tempdrl/env.py <<'TEMPDRL_EOF'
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
TEMPDRL_EOF

cat > tempdrl/encoders.py <<'TEMPDRL_EOF'
from __future__ import annotations

import torch
from torch import nn


class TemporalEncoder(nn.Module):
    def __init__(self, input_features: int = 7, window_size: int = 32,
                 embedding_dim: int = 64, heads: int = 8, layers: int = 2,
                 positional: bool = True, pooling: str = "last",
                 dropout: float = 0.1):
        super().__init__()
        if pooling not in {"last", "query", "mean"}:
            raise ValueError("pooling must be last, query, or mean")
        self.positional = positional
        self.pooling = pooling
        self.window_size = window_size
        self.input_projection = nn.Linear(input_features, embedding_dim)
        if positional:
            position = torch.arange(window_size).unsqueeze(1).float()
            angle = position / (10000 ** (torch.arange(0, embedding_dim, 2).float()
                                          / embedding_dim))
            pe = torch.zeros(window_size, embedding_dim)
            pe[:, 0::2] = torch.sin(angle)
            pe[:, 1::2] = torch.cos(angle[:, :pe[:, 1::2].shape[1]])
            self.register_buffer("position_encoding", pe)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=heads, dim_feedforward=embedding_dim * 4,
            dropout=dropout, batch_first=True, activation="relu", norm_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.query = nn.Parameter(torch.zeros(1, 1, embedding_dim)) if pooling == "query" else None
        self.query_attention = nn.MultiheadAttention(
            embedding_dim, heads, batch_first=True
        ) if pooling == "query" else None
        self.output_dim = embedding_dim

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(windows)
        if self.positional:
            x = x + self.position_encoding[:x.shape[1]]
        x = self.transformer(x)
        if self.pooling == "last":
            return x[:, -1]
        if self.pooling == "mean":
            return x.mean(dim=1)
        query = self.query.expand(x.shape[0], -1, -1)
        pooled, _ = self.query_attention(query, x, x)
        return pooled.squeeze(1)


class FlattenMLP(nn.Module):
    def __init__(self, input_features: int, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features, 256), nn.ReLU(),
            nn.Linear(256, output_dim), nn.ReLU(),
        )
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

TEMPDRL_EOF

cat > tempdrl/sac.py <<'TEMPDRL_EOF'
from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch import nn

from .encoders import FlattenMLP, TemporalEncoder

# transformer: TemporalEncoder on the 32x7 window
# mlp:         FlattenMLP on the 32x7 window
# latest:      latest price vector only (the paper's MLP-DRL baseline)
# flat:        raw flattened window fed directly to the actor and critics
ENCODERS = ("transformer", "mlp", "latest", "flat")
N_FEATURES = 7


class ReplayBuffer:
    """Replay buffer with n-step returns.

    ``done`` marks a true terminal transition (no bootstrap). ``episode_end`` marks the
    last transition of an episode, including time-limit truncations that must still
    bootstrap; it defaults to ``done``. Every transition is stored once: windows that
    would run past the episode end are flushed with a shorter horizon. For each stored
    item the bootstrap discount ``gamma ** length`` is kept in ``self.discounts``.
    """

    def __init__(self, capacity: int = 100_000, n_step: int = 1, gamma: float = 0.999):
        self.capacity = capacity
        self.items: list[tuple] = []
        self.discounts: list[float] = []
        self.position = 0
        self.n_step = n_step
        self.gamma = gamma
        self.pending: list[tuple] = []

    def push(self, state, action, reward, next_state, done, episode_end=None):
        end = bool(done) or bool(episode_end)
        self.pending.append((state, action, float(reward), next_state, float(done)))
        if len(self.pending) >= self.n_step:
            self._emit(self.n_step)
            self.pending.pop(0)
        if end:
            while self.pending:
                self._emit(len(self.pending))
                self.pending.pop(0)

    def _emit(self, length: int):
        window = self.pending[:length]
        reward = sum((self.gamma ** j) * step[2] for j, step in enumerate(window))
        first, last = window[0], window[-1]
        item = (first[0], first[1], reward, last[3], last[4])
        discount = self.gamma ** length
        if len(self.items) < self.capacity:
            self.items.append(item)
            self.discounts.append(discount)
        else:
            self.items[self.position] = item
            self.discounts[self.position] = discount
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int):
        count = min(batch_size, len(self.items))
        indices = random.sample(range(len(self.items)), count)
        states, actions, rewards, next_states, dones = zip(
            *(self.items[i] for i in indices)
        )
        discounts = [self.discounts[i] for i in indices]
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.float32),
            np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32).reshape(-1, 1),
            np.asarray(discounts, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self):
        return len(self.items)


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 5, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state: torch.Tensor):
        mean = self.net(state)
        log_std = self.log_std.clamp(-20, 2)
        dist = torch.distributions.Normal(mean, log_std.exp())
        raw = dist.rsample()
        action = torch.tanh(raw)
        log_prob = dist.log_prob(raw) - torch.log(1 - action.square() + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def deterministic(self, state: torch.Tensor):
        return torch.tanh(self.net(state))


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 5, hidden: int = 256,
                 quantiles: int = 1):
        super().__init__()
        self.quantiles = quantiles
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, quantiles),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        return self.net(torch.cat((state, action), dim=-1))


class SACAgent:
    """SAC with an optional trainable state encoder.

    The encoder is trained by the critic loss (as in SAC-AE / DrQ); the actor and the
    entropy temperature see detached features. A target encoder, updated by Polyak
    averaging, provides the features of the target critics.
    """

    def __init__(self, state_dim: int, action_dim: int = 5, seed: int = 42,
                 gamma: float = 0.999, lr: float = 3e-4,
                 encoder: str = "flat", window_size: int = 32,
                 positional: bool = True, pooling: str = "last",
                 n_step: int = 5, dropout: float = 0.1, tau: float = 0.005):
        if encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gamma = gamma
        self.tau = tau
        self.encoder_name = encoder
        self.window_size = window_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.window_dim = window_size * N_FEATURES

        self.feature_encoder = None
        if encoder == "flat":
            policy_state_dim = state_dim
        else:
            extras_dim = state_dim - self.window_dim
            if extras_dim < 0:
                raise ValueError("state_dim is smaller than the price window")
            if encoder == "transformer":
                self.feature_encoder = TemporalEncoder(
                    window_size=window_size, positional=positional,
                    pooling=pooling, dropout=dropout,
                ).to(self.device)
                feature_dim = self.feature_encoder.output_dim
            elif encoder == "mlp":
                self.feature_encoder = FlattenMLP(self.window_dim).to(self.device)
                feature_dim = self.feature_encoder.output_dim
            else:  # latest
                feature_dim = N_FEATURES
            policy_state_dim = feature_dim + extras_dim

        self.target_encoder = None
        self.encoder_optimizer = None
        if self.feature_encoder is not None:
            self.target_encoder = copy.deepcopy(self.feature_encoder)
            self.target_encoder.eval()
            for parameter in self.target_encoder.parameters():
                parameter.requires_grad_(False)
            self.encoder_optimizer = torch.optim.Adam(
                self.feature_encoder.parameters(), lr=lr
            )

        self.actor = Actor(policy_state_dim, action_dim).to(self.device)
        self.critics = [
            Critic(policy_state_dim, action_dim).to(self.device),
            Critic(policy_state_dim, action_dim).to(self.device),
        ]
        self.target_critics = [copy.deepcopy(q).to(self.device) for q in self.critics]
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizers = [
            torch.optim.Adam(q.parameters(), lr=lr) for q in self.critics
        ]
        self.log_alpha = torch.tensor(0.0, requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(action_dim)
        self.buffer = ReplayBuffer(n_step=n_step, gamma=gamma)

    # ------------------------------------------------------------------ features
    def _features(self, states: torch.Tensor, encoder: nn.Module | None):
        if self.encoder_name == "flat":
            return states
        window = states[:, :self.window_dim].reshape(-1, self.window_size, N_FEATURES)
        extras = states[:, self.window_dim:]
        features = window[:, -1] if self.encoder_name == "latest" else encoder(window)
        return torch.cat((features, extras), dim=-1)

    def _encode_eval(self, states: torch.Tensor):
        if self.feature_encoder is None:
            return self._features(states, None)
        was_training = self.feature_encoder.training
        self.feature_encoder.eval()
        try:
            return self._features(states, self.feature_encoder)
        finally:
            self.feature_encoder.train(was_training)

    def encode_state(self, state: np.ndarray):
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        return self._encode_eval(tensor.unsqueeze(0))

    def encode_states(self, states: np.ndarray):
        tensor = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        return self._features(tensor, self.feature_encoder)

    # -------------------------------------------------------------------- acting
    def select_action(self, state: np.ndarray, explore: bool = True):
        with torch.no_grad():
            features = self.encode_state(state)
            if explore:
                action, _ = self.actor(features)
            else:
                action = self.actor.deterministic(features)
        return action.squeeze(0).cpu().numpy()

    # ------------------------------------------------------------------ learning
    def update(self, batch_size: int = 256):
        if len(self.buffer) < batch_size:
            return None
        states, actions, rewards, next_states, dones, discounts = self.buffer.sample(
            batch_size
        )
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device)
        rewards = torch.as_tensor(rewards, device=self.device)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device)
        discounts = torch.as_tensor(discounts, device=self.device)
        alpha = self.log_alpha.exp().detach()

        # Online features carry the gradient of the critic loss into the encoder.
        if self.feature_encoder is not None:
            self.feature_encoder.train()
        features = self._features(states, self.feature_encoder)

        with torch.no_grad():
            if self.feature_encoder is not None:
                self.feature_encoder.eval()
            next_policy_features = self._features(next_states, self.feature_encoder)
            next_target_features = self._features(next_states, self.target_encoder)
            if self.feature_encoder is not None:
                self.feature_encoder.train()
            next_actions, next_log_probs = self.actor(next_policy_features)
            next_q = torch.min(
                torch.cat([
                    q(next_target_features, next_actions) for q in self.target_critics
                ], dim=-1),
                dim=-1,
                keepdim=True,
            ).values
            target_q = rewards + (1.0 - dones) * discounts * (next_q - alpha * next_log_probs)

        critic_losses = [
            torch.mean((critic(features, actions) - target_q) ** 2)
            for critic in self.critics
        ]
        critic_loss = sum(critic_losses)
        for optimizer in self.critic_optimizers:
            optimizer.zero_grad()
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad()
        critic_loss.backward()
        for optimizer in self.critic_optimizers:
            optimizer.step()
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.step()

        # Actor: the gradient flows through Q(s, pi(s)); critics and encoder stay fixed.
        actor_features = features.detach()
        for critic in self.critics:
            critic.requires_grad_(False)
        new_actions, log_probs = self.actor(actor_features)
        q_value = torch.min(
            torch.cat([q(actor_features, new_actions) for q in self.critics], dim=-1),
            dim=-1,
            keepdim=True,
        ).values
        actor_loss = (alpha * log_probs - q_value).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        for critic in self.critics:
            critic.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (log_probs.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self._soft_update()
        return float(np.mean([loss.item() for loss in critic_losses])), float(actor_loss.item())

    def _soft_update(self):
        pairs = list(zip(self.critics, self.target_critics))
        if self.feature_encoder is not None:
            pairs.append((self.feature_encoder, self.target_encoder))
        with torch.no_grad():
            for source, target in pairs:
                for parameter, target_parameter in zip(
                    source.parameters(), target.parameters()
                ):
                    target_parameter.mul_(1.0 - self.tau)
                    target_parameter.add_(parameter * self.tau)

    # --------------------------------------------------------------- checkpoints
    def state_dict(self):
        return {
            "meta": {
                "encoder": self.encoder_name,
                "window_size": self.window_size,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            },
            "actor": self.actor.state_dict(),
            "critics": [q.state_dict() for q in self.critics],
            "target_critics": [q.state_dict() for q in self.target_critics],
            "feature_encoder": (
                None if self.feature_encoder is None
                else self.feature_encoder.state_dict()
            ),
            "target_encoder": (
                None if self.target_encoder is None
                else self.target_encoder.state_dict()
            ),
            "log_alpha": self.log_alpha.detach().cpu(),
        }

    def load_state_dict(self, payload: dict):
        if payload["meta"]["encoder"] != self.encoder_name:
            raise ValueError("checkpoint was trained with a different encoder")
        self.actor.load_state_dict(payload["actor"])
        for critic, state in zip(self.critics, payload["critics"]):
            critic.load_state_dict(state)
        for critic, state in zip(self.target_critics, payload["target_critics"]):
            critic.load_state_dict(state)
        if self.feature_encoder is not None:
            self.feature_encoder.load_state_dict(payload["feature_encoder"])
            self.target_encoder.load_state_dict(payload["target_encoder"])
        with torch.no_grad():
            self.log_alpha.copy_(payload["log_alpha"].to(self.device))
TEMPDRL_EOF

cat > scripts/train_sac_real.py <<'TEMPDRL_EOF'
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
TEMPDRL_EOF

cat > tests/test_regressions.py <<'TEMPDRL_EOF'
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
TEMPDRL_EOF

cat > README.md <<'TEMPDRL_EOF'
# TempDRL Battery Optimization

Research implementation for temporal-aware DRL battery bidding in NEM spot and
contingency FCAS markets. It provides:

- a gymnasium environment with exact energy accounting: the SoC only moves with
  the energy traded on the spot market (plus delivered contingency energy), and
  every MWh crossing the meter is settled at the spot price;
- a net signed power command and a softmax market allocation over spot, FCAS
  raise, FCAS lower and idle (logits are scaled so that any corner of the simplex
  can be reached), with FCAS enablement capped at `fcas_power_mw`;
- potential-based shaping (`Phi = EMA(spot) x stored energy`) and `asinh` scaling
  of every price-like input;
- SAC with n-step returns (bootstrap discount `gamma^n`), time-limit truncation,
  and a trainable encoder: `transformer`, `mlp` (flattened window), `latest`
  (latest price vector only, the paper's MLP baseline) or `flat` (raw state);
- positional encoding and last-token / mean / learned-query pooling;
- bootstrap, seed and revenue-distribution evaluation helpers;
- synthetic stress data and a configurable CSV interface.

## Installation

```bash
python -m pip install -e .
python -m pytest
```

## Quick demo

```python
from tempdrl.demo import run_demo

print(run_demo(days=30))
```

## Real-price CSV format

Supply chronological 5-minute rows with seven columns:

```text
spot,fast_raise,fast_lower,slow_raise,slow_lower,delayed_raise,delayed_lower
```

Use `JointBatteryEnv(prices, mode="joint")`; `mode` can be `spot`, `fcas` or
`joint` and masks the corresponding markets. The environment does not invent NEM
contingency events: pass `contingency_events` with shape `(time, 2)` (raise flag,
lower flag) when dispatch evidence is available. Episodes end by truncation, never
by termination.

## Training

```bash
python scripts/train_sac_real.py --region VIC --encoder transformer --episodes 300
```

Episodes last 288 steps (one day) by default; use `--steps 2016` for weekly
episodes. Checkpoints (`sac_<encoder>_<region>_seed_<seed>.pt`) contain the actor,
critics, target networks, encoder, target encoder and the entropy temperature.

## Experiment helpers

Use `chronological_split` for a train/validation/test separation and
`rolling_origin_slices` for rolling-origin evaluation.

Use `evaluate_fixed_policy` to run a reference policy over multiple seeds and
obtain seed totals plus a bootstrap confidence interval. These helpers require
real chronological market data before yielding scientific NEM results.

## Real NEM data

The November-December 2016 test data and the full 2016 regional data can be
recreated with:

```bash
python scripts/build_nem2016_dataset.py
python scripts/run_real_fixed_policy.py --seeds 1 2 3
```

Data is sourced from AEMO MMS `DISPATCHPRICE` through NEMOSIS. The generated
`data/nem2016/manifest.json` records available regions and timestamp gaps.

## Long-range NEM dataset

Download 2016-2025 for all five NEM regions with:

```bash
python scripts/build_nem2016_dataset.py \
  --start '2016/01/01 00:00:00' \
  --end '2025/12/31 23:59:59' \
  --output data/nem2016_2025
```

The builder uses a chronological 80/20 train/test split. It writes regional
train/test Parquet files, combined CSV vectors, and a manifest with source,
range, timestamp-gap, and split metadata.

## European day-ahead prices

Install the project dependencies and set an ENTSO-E Transparency Platform API
token:

```bash
export ENTSOE_API_KEY='<your-token>'
python scripts/collect_european_prices.py \
  --start 2016-01-01 --end 2025-12-31 --dry-run
```

Remove `--dry-run` to collect all configured bidding zones.

## Known modelling simplifications

- The three raise (and the three lower) FCAS prices are averaged into one raise
  and one lower price; the agent does not choose between fast, slow and delayed
  services.
- Degradation is a flat cost per MWh of throughput; efficiencies are constant.
- Contingency events are not available in the repository data; the environment
  defaults to none.
- No price-quantity bands or clearing model: the battery is a price taker.
TEMPDRL_EOF

cat > .gitignore <<'TEMPDRL_EOF'
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
checkpoints/
data/nemosis_cache/
data/nem2016_2025/*_all.csv
TEMPDRL_EOF

cat <<'NOTES'
Fixes applied. Next steps:
  1. python -m pip install -e . && python -m pytest        # expect 23 passed
  2. Old checkpoints and data/*/fixed_policy_results.json came from the buggy code.
     Regenerate the reference numbers:
       python scripts/run_real_fixed_policy.py --seeds 1 2 3
     and retrain before comparing encoders (old checkpoints are not loadable).
  3. Optional: stop tracking generated files (.gitignore only affects untracked files;
     the history keeps the old blobs):
       git rm -r --cached checkpoints data/nemosis_cache tempdrl_battery.egg-info tests/__pycache__
       git rm --cached data/nem2016_2025/*_all.csv
NOTES
