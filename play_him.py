from __future__ import annotations

import warp as wp
wp.config.enable_backward = False

import argparse
import glob
import os
import sys
import time

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config

from sim_wheel_dog_task import register, register_stairs
from him_rsl_rl import HIMActorCritic


def find_latest_checkpoint(exp_dir: str) -> str:
    ckpts = glob.glob(os.path.join(exp_dir, "*", "model_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"未在 {exp_dir} 下找到任何 model_*.pt 文件")
    return max(ckpts, key=os.path.getmtime)


def main():
    parser = argparse.ArgumentParser(description="Play WheelDog HIMLoco policy")
    parser.add_argument("--task", type=str, default="IsaacContrib-Velocity-Stairs-SimDog-v0")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--num_envs", type=int, default=50)
    parser.add_argument("--checkpoint", type=str, default=None, help="指定 model_xxx.pt 路径，默认加载最新")
    parser.add_argument("--real_time", action="store_true", default=True, help="按真实时间步长回放")
    add_launcher_args(parser)
    args_cli, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args

    register()
    register_stairs()

    exp_name = args_cli.experiment_name or (
        "wheel_dog_flat_him" if "Flat" in args_cli.task else "wheel_dog_stairs_him"
    )
    ckpt_path = args_cli.checkpoint or find_latest_checkpoint(
        os.path.join("logs", "him_rsl_rl", exp_name)
    )
    print(f"[HIMLoco Play] Loading checkpoint: {ckpt_path}")

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.one_step_obs.enable_corruption = False
    if getattr(env_cfg.events, "push_robot", None) is not None:
        env_cfg.events.push_robot = None

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)
        device = env.unwrapped.device

        obs_dict, _ = env.reset()
        obs_history_dim = obs_dict["policy"].shape[-1]
        one_step_obs_dim = obs_dict["one_step_obs"].shape[-1]
        critic_obs_dim = obs_dict["critic"].shape[-1]
        num_actions = env.unwrapped.action_manager.total_action_dim

        actor_critic = HIMActorCritic(
            obs_history_dim=obs_history_dim,
            one_step_obs_dim=one_step_obs_dim,
            critic_obs_dim=critic_obs_dim,
            num_actions=num_actions,
        ).to(device)

        ckpt = torch.load(ckpt_path, map_location=device)
        actor_critic.load_state_dict(ckpt["model_state_dict"])
        actor_critic.eval()

        dt = env.unwrapped.step_dt
        print("[HIMLoco Play] Running... 按 Ctrl+C 退出")
        try:
            with torch.inference_mode():
                while True:
                    t0 = time.time()
                    obs_history = obs_dict["policy"].to(device)
                    one_step_obs = obs_dict["one_step_obs"].to(device)
                    actions = actor_critic.act_inference(obs_history, one_step_obs)
                    obs_dict, _, _, _, _ = env.step(actions)
                    if args_cli.real_time:
                        sleep_t = dt - (time.time() - t0)
                        if sleep_t > 0:
                            time.sleep(sleep_t)
        except KeyboardInterrupt:
            pass
        finally:
            env.close()


if __name__ == "__main__":
    main()