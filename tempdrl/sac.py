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
