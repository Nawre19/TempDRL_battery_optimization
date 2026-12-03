from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch import nn

from .encoders import FlattenMLP, TemporalEncoder


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000, n_step: int = 1, gamma: float = 0.999):
        self.capacity = capacity
        self.items: list[tuple] = []
        self.position = 0
        self.n_step = n_step
        self.gamma = gamma
        self.pending: list[tuple] = []

    def push(self, *transition):
        item = tuple(transition)
        self.pending.append(item)
        if len(self.pending) < self.n_step and not bool(item[4]):
            return
        reward = 0.0
        for step, pending_item in enumerate(self.pending[:self.n_step]):
            reward += (self.gamma ** step) * float(pending_item[2])
        first = self.pending[0]
        last = self.pending[min(self.n_step - 1, len(self.pending) - 1)]
        item = (first[0], first[1], reward, last[3], last[4])
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            self.items[self.position] = item
        self.position = (self.position + 1) % self.capacity
        if bool(last[4]):
            self.pending.clear()
        else:
            self.pending.pop(0)

    def sample(self, batch_size: int):
        batch = random.sample(self.items, min(batch_size, len(self.items)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.float32),
            np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self):
        return len(self.items)


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 5, hidden: int = 256,
                 encoder: nn.Module | None = None):
        super().__init__()
        self.encoder = encoder
        input_dim = state_dim if encoder is None else state_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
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
    def __init__(self, state_dim: int, action_dim: int = 5, seed: int = 42,
                 gamma: float = 0.999, lr: float = 3e-4,
                 encoder: str = "latest", window_size: int = 32,
                 positional: bool = True, pooling: str = "last"):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gamma = gamma
        if encoder == "transformer":
            self.feature_encoder = TemporalEncoder(
                window_size=window_size, positional=positional, pooling=pooling
            ).to(self.device)
            policy_state_dim = 64 + 8
        elif encoder == "mlp":
            self.feature_encoder = FlattenMLP(window_size * 7).to(self.device)
            policy_state_dim = 128 + 8
        else:
            self.feature_encoder = None
            policy_state_dim = state_dim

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
        self.buffer = ReplayBuffer(n_step=5, gamma=gamma)

    def encode_state(self, state: np.ndarray):
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        if self.feature_encoder is None:
            return state_tensor
        window = state_tensor[:, :32 * 7].reshape(-1, 32, 7)
        extras = state_tensor[:, 32 * 7:]
        features = self.feature_encoder(window)
        return torch.cat((features, extras), dim=-1)

    def encode_states(self, states: np.ndarray):
        state_tensor = torch.as_tensor(
            states, dtype=torch.float32, device=self.device
        )
        if self.feature_encoder is None:
            return state_tensor
        window = state_tensor[:, :32 * 7].reshape(-1, 32, 7)
        extras = state_tensor[:, 32 * 7:]
        features = self.feature_encoder(window)
        return torch.cat((features, extras), dim=-1)

    def select_action(self, state: np.ndarray, explore: bool = True):
        state_tensor = self.encode_state(state)
        action, _ = self.actor(state_tensor)
        action = action.squeeze(0).detach().cpu().numpy()
        return action

    def update(self, batch_size: int = 256):
        if len(self.buffer) < batch_size:
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(batch_size)
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device)
        rewards = torch.as_tensor(rewards, device=self.device)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device)
        states = self.encode_states(states)
        next_states = self.encode_states(next_states)
        states = states.detach()
        next_states = next_states.detach()

        with torch.no_grad():
            next_actions, next_log_probs = self.actor(next_states)
            target_q = torch.min(
                torch.cat([
                    q(next_states, next_actions)
                    for q in self.target_critics
                ], dim=-1),
                dim=-1,
                keepdim=True,
            ).values
            target_q = rewards + (1 - dones) * self.gamma * (
                target_q - self.log_alpha.exp() * next_log_probs
            )

        critic_losses = []
        critic_loss = torch.tensor(0.0, device=self.device)
        for critic, optimizer in zip(self.critics, self.critic_optimizers):
            current_q = critic(states, actions)
            loss = torch.mean((current_q - target_q) ** 2)
            critic_loss = critic_loss + loss
            critic_losses.append(float(loss.item()))
        for optimizer in self.critic_optimizers:
            optimizer.zero_grad()
        critic_loss.backward()
        for optimizer in self.critic_optimizers:
            optimizer.step()

        for q, target_q_net in zip(self.critics, self.target_critics):
            for param, target_param in zip(q.parameters(), target_q_net.parameters()):
                target_param.data.mul_(0.995)
                target_param.data.add_(param.data * 0.005)

        new_actions, log_probs = self.actor(states)
        q_values = torch.cat([
            q(states, new_actions) for q in self.critics
        ], dim=-1)
        q_value = torch.min(q_values.detach(), dim=-1, keepdim=True).values
        actor_loss = (self.log_alpha.exp() * log_probs - q_value).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        return float(np.mean(critic_losses)), float(actor_loss.item())

