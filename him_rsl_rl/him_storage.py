from __future__ import annotations
import torch


class HIMRolloutStorage:
    class Transition:
        def __init__(self):
            self.obs_history = None
            self.one_step_obs = None
            self.next_one_step_obs = None
            self.critic_obs = None
            self.vel_gt = None
            self.actions = None
            self.rewards = None
            self.dones = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None

        def clear(self):
            self.__init__()

    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        obs_history_dim: int,
        one_step_obs_dim: int,
        critic_obs_dim: int,
        num_actions: int,
        device: str = "cuda",
    ):
        self.device = device
        self.num_envs = num_envs
        self.num_transitions_per_env = num_transitions_per_env

        self.obs_history = torch.zeros(num_transitions_per_env, num_envs, obs_history_dim, device=device)
        self.one_step_obs = torch.zeros(num_transitions_per_env, num_envs, one_step_obs_dim, device=device)
        self.next_one_step_obs = torch.zeros(num_transitions_per_env, num_envs, one_step_obs_dim, device=device)
        self.critic_obs = torch.zeros(num_transitions_per_env, num_envs, critic_obs_dim, device=device)
        self.vel_gt = torch.zeros(num_transitions_per_env, num_envs, 3, device=device)

        self.actions = torch.zeros(num_transitions_per_env, num_envs, num_actions, device=device)
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=device).byte()
        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, num_actions, device=device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, num_actions, device=device)

        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.step = 0

    def add_transitions(self, t: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        self.obs_history[self.step].copy_(t.obs_history)
        self.one_step_obs[self.step].copy_(t.one_step_obs)
        self.next_one_step_obs[self.step].copy_(t.next_one_step_obs)
        self.critic_obs[self.step].copy_(t.critic_obs)
        self.vel_gt[self.step].copy_(t.vel_gt)
        self.actions[self.step].copy_(t.actions)
        self.rewards[self.step].copy_(t.rewards.view(-1, 1))
        self.dones[self.step].copy_(t.dones.view(-1, 1))
        self.values[self.step].copy_(t.values)
        self.actions_log_prob[self.step].copy_(t.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(t.action_mean)
        self.sigma[self.step].copy_(t.action_sigma)
        self.step += 1

    def clear(self):
        self.step = 0

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float):
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            next_values = last_values if step == self.num_transitions_per_env - 1 else self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 5):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        obs_history = self.obs_history.flatten(0, 1)
        one_step_obs = self.one_step_obs.flatten(0, 1)
        next_one_step_obs = self.next_one_step_obs.flatten(0, 1)
        critic_obs = self.critic_obs.flatten(0, 1)
        vel_gt = self.vel_gt.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)

        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                idx = indices[start:end]
                yield (
                    obs_history[idx],
                    one_step_obs[idx],
                    next_one_step_obs[idx],
                    critic_obs[idx],
                    vel_gt[idx],
                    actions[idx],
                    values[idx],
                    advantages[idx],
                    returns[idx],
                    old_actions_log_prob[idx],
                    old_mu[idx],
                    old_sigma[idx],
                )