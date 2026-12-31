from __future__ import annotations
import torch
import torch.nn as nn
import torch.optim as optim
from .him_actor_critic import HIMActorCritic
from .him_storage import HIMRolloutStorage


class HIMPPO:
    def __init__(
        self,
        actor_critic: HIMActorCritic,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        desired_kl: float = 0.01,
        vel_loss_weight: float = 1.0,
        swap_loss_weight: float = 1.0,
        device: str = "cuda",
    ):
        self.device = device
        self.actor_critic = actor_critic.to(device)
        self.storage: HIMRolloutStorage | None = None
        self.transition = HIMRolloutStorage.Transition()

        # 只优化 Actor / Critic / std，Estimator 由其独立优化器更新
        ppo_params = (
            list(self.actor_critic.actor.parameters())
            + list(self.actor_critic.critic.parameters())
            + [self.actor_critic.std]
        )
        self.optimizer = optim.Adam(ppo_params, lr=learning_rate)

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.learning_rate = learning_rate
        self.vel_loss_weight = vel_loss_weight
        self.swap_loss_weight = swap_loss_weight

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        obs_history_dim: int,
        one_step_obs_dim: int,
        critic_obs_dim: int,
        num_actions: int,
    ):
        self.storage = HIMRolloutStorage(
            num_envs,
            num_transitions_per_env,
            obs_history_dim,
            one_step_obs_dim,
            critic_obs_dim,
            num_actions,
            self.device,
        )

    def act(self, obs_history: torch.Tensor, one_step_obs: torch.Tensor, critic_obs: torch.Tensor, vel_gt: torch.Tensor):
        self.transition.actions = self.actor_critic.act(obs_history, one_step_obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        self.transition.obs_history = obs_history
        self.transition.one_step_obs = one_step_obs
        self.transition.critic_obs = critic_obs
        self.transition.vel_gt = vel_gt
        return self.transition.actions

    def process_env_step(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        timeouts: torch.Tensor,
        next_one_step_obs: torch.Tensor,
    ):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        self.transition.next_one_step_obs = next_one_step_obs.clone()
        # Time-out bootstrapping
        self.transition.rewards += self.gamma * torch.squeeze(
            self.transition.values * timeouts.unsqueeze(1).to(self.device), 1
        )
        self.storage.add_transitions(self.transition)
        self.transition.clear()

    def compute_returns(self, last_critic_obs: torch.Tensor):
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_vel_loss = 0.0
        mean_swap_loss = 0.0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (
            obs_history_b,
            one_step_obs_b,
            next_one_step_obs_b,
            critic_obs_b,
            vel_gt_b,
            actions_b,
            target_values_b,
            advantages_b,
            returns_b,
            old_actions_log_prob_b,
            old_mu_b,
            old_sigma_b,
        ) in generator:
            # 1) 更新 HIM Estimator
            vel_loss, swap_loss = self.actor_critic.estimator.update(
                obs_history_b,
                next_one_step_obs_b,
                vel_gt_b,
                vel_loss_weight=self.vel_loss_weight,
                swap_loss_weight=self.swap_loss_weight,
            )

            # 2) 更新 PPO Actor & Critic
            self.actor_critic.update_distribution(obs_history_b, one_step_obs_b)
            actions_log_prob_b = self.actor_critic.get_actions_log_prob(actions_b)
            value_b = self.actor_critic.evaluate(critic_obs_b)
            mu_b = self.actor_critic.action_mean
            sigma_b = self.actor_critic.action_std
            entropy_b = self.actor_critic.entropy

            # 自适应学习率 (KL)
            if self.desired_kl is not None:
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_b / old_sigma_b + 1e-5)
                        + (torch.square(old_sigma_b) + torch.square(old_mu_b - mu_b))
                        / (2.0 * torch.square(sigma_b))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob_b - torch.squeeze(old_actions_log_prob_b))
            surrogate = -torch.squeeze(advantages_b) * ratio
            surrogate_clipped = -torch.squeeze(advantages_b) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_b + (value_b - target_values_b).clamp(-self.clip_param, self.clip_param)
                value_losses = (value_b - returns_b).pow(2)
                value_losses_clipped = (value_clipped - returns_b).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_b - value_b).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_b.mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_vel_loss += vel_loss
            mean_swap_loss += swap_loss

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.storage.clear()
        return {
            "value_loss": mean_value_loss / num_updates,
            "surrogate_loss": mean_surrogate_loss / num_updates,
            "vel_loss": mean_vel_loss / num_updates,
            "swap_loss": mean_swap_loss / num_updates,
            "lr": self.learning_rate,
        }