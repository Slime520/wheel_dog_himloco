from __future__ import annotations
import torch
import torch.nn as nn
from torch.distributions import Normal
from .him_estimator import HIMEstimator


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers = []
    curr = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(curr, h))
        layers.append(nn.ELU())
        curr = h
    layers.append(nn.Linear(curr, out_dim))
    return nn.Sequential(*layers)


class HIMActorCritic(nn.Module):
    def __init__(
        self,
        obs_history_dim: int,
        one_step_obs_dim: int,
        critic_obs_dim: int,
        num_actions: int,
        actor_hidden_dims: tuple[int, ...] = (512, 256, 128),
        critic_hidden_dims: tuple[int, ...] = (512, 256, 128),
        latent_dim: int = 16,
        init_noise_std: float = 1.0,
        estimator_lr: float = 1e-3,
    ):
        super().__init__()
        self.estimator = HIMEstimator(
            obs_history_dim=obs_history_dim,
            one_step_obs_dim=one_step_obs_dim,
            latent_dim=latent_dim,
            learning_rate=estimator_lr,
        )

        # Actor 输入: [one_step_obs, vel_hat (3), latent (16)]
        actor_in_dim = one_step_obs_dim + 3 + latent_dim
        self.actor = _build_mlp(actor_in_dim, actor_hidden_dims, num_actions)
        self.critic = _build_mlp(critic_obs_dim, critic_hidden_dims, 1)

        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)

    def _actor_mean(self, obs_history: torch.Tensor, one_step_obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            vel_hat, latent = self.estimator(obs_history)
        actor_in = torch.cat([one_step_obs, vel_hat, latent], dim=-1)
        return self.actor(actor_in)

    def update_distribution(self, obs_history: torch.Tensor, one_step_obs: torch.Tensor):
        mean = self._actor_mean(obs_history, one_step_obs)
        std = torch.clamp(self.std, min=1e-2)
        self.distribution = Normal(mean, mean * 0.0 + std)

    def act(self, obs_history: torch.Tensor, one_step_obs: torch.Tensor) -> torch.Tensor:
        self.update_distribution(obs_history, one_step_obs)
        return self.distribution.sample()

    def act_inference(self, obs_history: torch.Tensor, one_step_obs: torch.Tensor) -> torch.Tensor:
        return self._actor_mean(obs_history, one_step_obs)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def evaluate(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs)