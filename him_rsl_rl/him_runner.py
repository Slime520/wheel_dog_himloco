from __future__ import annotations
import os
import time
from collections import deque
import torch
from torch.utils.tensorboard import SummaryWriter

from .him_actor_critic import HIMActorCritic
from .him_ppo import HIMPPO


def _fmt_time(seconds: float) -> str:
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


class HIMOnPolicyRunner:
    def __init__(
        self,
        env,
        log_dir: str,
        num_steps_per_env: int = 24,
        save_interval: int = 100,
        device: str = "cuda",
    ):
        self.env = env
        self.log_dir = log_dir
        self.num_steps_per_env = num_steps_per_env
        self.save_interval = save_interval
        self.device = device

        obs_dict, _ = self.env.reset()
        self.obs_history_dim = obs_dict["policy"].shape[-1]
        self.one_step_obs_dim = obs_dict["one_step_obs"].shape[-1]
        self.critic_obs_dim = obs_dict["critic"].shape[-1]
        self.num_envs = obs_dict["policy"].shape[0]
        self.num_actions = self.env.unwrapped.action_manager.total_action_dim

        self.actor_critic = HIMActorCritic(
            obs_history_dim=self.obs_history_dim,
            one_step_obs_dim=self.one_step_obs_dim,
            critic_obs_dim=self.critic_obs_dim,
            num_actions=self.num_actions,
        ).to(self.device)

        self.alg = HIMPPO(self.actor_critic, device=self.device)
        self.alg.init_storage(
            self.num_envs,
            self.num_steps_per_env,
            self.obs_history_dim,
            self.one_step_obs_dim,
            self.critic_obs_dim,
            self.num_actions,
        )

        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.log_dir)
        self.current_learning_iteration = 0
        self.tot_timesteps = 0
        self.tot_time = 0.0

    def _get_vel_gt(self) -> torch.Tensor:
        vel = self.env.unwrapped.scene["robot"].data.root_lin_vel_b.to(self.device)
        return torch.nan_to_num(vel, nan=0.0, posinf=0.0, neginf=0.0).clamp(-25.0, 25.0)

    def learn(self, num_learning_iterations: int):
        obs_dict, _ = self.env.reset()
        obs_history = obs_dict["policy"].to(self.device)
        one_step_obs = obs_dict["one_step_obs"].to(self.device)
        critic_obs = obs_dict["critic"].to(self.device)

        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations

        for it in range(start_iter, tot_iter):
            ep_infos = []
            start_collect = time.time()

            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    vel_gt = self._get_vel_gt()
                    actions = self.alg.act(obs_history, one_step_obs, critic_obs, vel_gt)
                    next_obs_dict, rewards, terminated, truncated, extras = self.env.step(actions)

                    if "log" in extras:
                        ep_infos.append(extras["log"])

                    next_obs_history = torch.nan_to_num(
                        next_obs_dict["policy"].to(self.device), nan=0.0, posinf=0.0, neginf=0.0
                    ).clamp(-100.0, 100.0)
                    next_one_step_obs = torch.nan_to_num(
                        next_obs_dict["one_step_obs"].to(self.device), nan=0.0, posinf=0.0, neginf=0.0
                    ).clamp(-100.0, 100.0)
                    next_critic_obs = torch.nan_to_num(
                        next_obs_dict["critic"].to(self.device), nan=0.0, posinf=0.0, neginf=0.0
                    ).clamp(-100.0, 100.0)
                    rewards = torch.nan_to_num(
                        rewards.to(self.device), nan=0.0, posinf=0.0, neginf=-10.0
                    ).clamp(-10.0, 10.0)
                    dones = (terminated | truncated).to(self.device)
                    timeouts = truncated.to(self.device)

                    self.alg.process_env_step(rewards, dones, timeouts, next_one_step_obs)

                    cur_reward_sum += rewards
                    cur_episode_length += 1
                    new_ids = (dones > 0).nonzero(as_tuple=False)
                    if len(new_ids) > 0:
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                    obs_history, one_step_obs, critic_obs = next_obs_history, next_one_step_obs, next_critic_obs

                self.alg.compute_returns(critic_obs)

            collection_time = time.time() - start_collect
            start_learn = time.time()
            metrics = self.alg.update()
            learn_time = time.time() - start_learn

            iter_time = collection_time + learn_time
            self.tot_time += iter_time
            steps_this_iter = self.num_steps_per_env * self.num_envs
            self.tot_timesteps += steps_this_iter
            fps = int(steps_this_iter / max(iter_time, 1e-6))

            mean_rew = sum(rewbuffer) / len(rewbuffer) if rewbuffer else 0.0
            mean_len = sum(lenbuffer) / len(lenbuffer) if lenbuffer else 0.0
            mean_std = self.actor_critic.std.mean().item()

            # 汇总 extras["log"] 分项指标
            ep_log_means: dict[str, float] = {}
            if ep_infos:
                for key in ep_infos[0]:
                    vals = []
                    for info in ep_infos:
                        if key not in info:
                            continue
                        v = info[key]
                        if isinstance(v, torch.Tensor):
                            vals.append(v.float().mean().item())
                        else:
                            vals.append(float(v))
                    if vals:
                        mean_v = sum(vals) / len(vals)
                        ep_log_means[key] = mean_v
                        self.writer.add_scalar(key, mean_v, it)

            self.writer.add_scalar("Train/mean_reward", mean_rew, it)
            self.writer.add_scalar("Train/mean_episode_length", mean_len, it)
            self.writer.add_scalar("Loss/value", metrics["value_loss"], it)
            self.writer.add_scalar("Loss/surrogate", metrics["surrogate_loss"], it)
            self.writer.add_scalar("Loss/vel_est", metrics["vel_loss"], it)
            self.writer.add_scalar("Loss/swap", metrics["swap_loss"], it)
            self.writer.add_scalar("Policy/mean_noise_std", mean_std, it)
            self.writer.add_scalar("Perf/total_fps", fps, it)

            self._log_console(
                it=it,
                tot_iter=tot_iter,
                start_iter=start_iter,
                fps=fps,
                collection_time=collection_time,
                learn_time=learn_time,
                iter_time=iter_time,
                mean_rew=mean_rew,
                mean_len=mean_len,
                mean_std=mean_std,
                metrics=metrics,
                ep_log_means=ep_log_means,
            )

            self.current_learning_iteration = it + 1
            if it % self.save_interval == 0 or it == tot_iter - 1:
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

        self.current_learning_iteration = tot_iter
        self.export_onnx(os.path.join(self.log_dir, "exported", "policy.onnx"))

    def _log_console(
        self,
        it: int,
        tot_iter: int,
        start_iter: int,
        fps: int,
        collection_time: float,
        learn_time: float,
        iter_time: float,
        mean_rew: float,
        mean_len: float,
        mean_std: float,
        metrics: dict[str, float],
        ep_log_means: dict[str, float],
    ):
        width = 80
        pad = 35
        title = f" Learning iteration {it}/{tot_iter} "
        done_iters = max(1, it - start_iter + 1)
        eta = (self.tot_time / done_iters) * (tot_iter - it - 1)

        lines = [
            "#" * width,
            title.center(width, " "),
            "",
            f"{'Total steps:':>{pad}} {self.tot_timesteps}",
            f"{'Steps per second:':>{pad}} {fps}",
            f"{'Collection time:':>{pad}} {collection_time:.3f}s",
            f"{'Learning time:':>{pad}} {learn_time:.3f}s",
            f"{'Mean value loss:':>{pad}} {metrics['value_loss']:.4f}",
            f"{'Mean surrogate loss:':>{pad}} {metrics['surrogate_loss']:.4f}",
            f"{'Mean vel est loss:':>{pad}} {metrics['vel_loss']:.4f}",
            f"{'Mean swap loss:':>{pad}} {metrics['swap_loss']:.4f}",
            f"{'Mean reward:':>{pad}} {mean_rew:.2f}",
            f"{'Mean episode length:':>{pad}} {mean_len:.2f}",
            f"{'Mean action std:':>{pad}} {mean_std:.2f}",
        ]
        for k, v in ep_log_means.items():
            lines.append(f"{k + ':':>{pad}} {v:.4f}")
        lines += [
            "-" * width,
            f"{'Iteration time:':>{pad}} {iter_time:.2f}s",
            f"{'Time elapsed:':>{pad}} {_fmt_time(self.tot_time)}",
            f"{'ETA:':>{pad}} {_fmt_time(eta)}",
            "",
        ]
        print("\n".join(lines), flush=True)

    def save(self, path: str):
        torch.save(
            {
                "model_state_dict": self.actor_critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "estimator_optimizer_state_dict": self.actor_critic.estimator.optimizer.state_dict(),
                "iter": self.current_learning_iteration,
            },
            path,
        )

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.actor_critic.load_state_dict(ckpt["model_state_dict"])
        self.alg.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.actor_critic.estimator.optimizer.load_state_dict(ckpt["estimator_optimizer_state_dict"])
        self.current_learning_iteration = ckpt.get("iter", 0)

    def export_onnx(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.actor_critic.eval()

        class _ExportWrapper(torch.nn.Module):
            def __init__(self, ac: HIMActorCritic):
                super().__init__()
                self.encoder = ac.estimator.encoder
                self.actor = ac.actor

            def forward(self, obs_history: torch.Tensor, one_step_obs: torch.Tensor):
                out = self.encoder(obs_history)
                vel_hat = out[..., :3]
                latent = torch.nn.functional.normalize(out[..., 3:], dim=-1, p=2)
                return self.actor(torch.cat([one_step_obs, vel_hat, latent], dim=-1))

        wrapper = _ExportWrapper(self.actor_critic).to("cpu").eval()
        dummy_hist = torch.zeros(1, self.obs_history_dim)
        dummy_one = torch.zeros(1, self.one_step_obs_dim)
        torch.onnx.export(
            wrapper,
            (dummy_hist, dummy_one),
            path,
            input_names=["obs_history", "one_step_obs"],
            output_names=["actions"],
            opset_version=18,
        )
        print(f"[HIMLoco] ONNX policy exported to: {path}")