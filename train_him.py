from __future__ import annotations

import warp as wp
wp.config.enable_backward = False

import argparse
import os
import sys
from datetime import datetime

import gymnasium as gym
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config

from sim_wheel_dog_task import register, register_stairs
from him_rsl_rl import HIMOnPolicyRunner


def main():
    parser = argparse.ArgumentParser(description="Train WheelDog with HIMLoco")
    parser.add_argument("--task", type=str, default="IsaacContrib-Velocity-Stairs-SimDog-v0")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--max_iterations", type=int, default=4000)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume")
    add_launcher_args(parser)
    args_cli, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args

    register()
    register_stairs()

    exp_name = args_cli.experiment_name or (
        "wheel_dog_flat_him" if "Flat" in args_cli.task else "wheel_dog_stairs_him"
    )

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    env_cfg.scene.num_envs = args_cli.num_envs

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)

        run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_dir = os.path.join("logs", "him_rsl_rl", exp_name, run_name)

        runner = HIMOnPolicyRunner(
            env=env,
            log_dir=log_dir,
            num_steps_per_env=24,
            save_interval=100,
            device=env.unwrapped.device,
        )
        if args_cli.resume:
            runner.load(args_cli.resume)

        runner.learn(num_learning_iterations=args_cli.max_iterations)
        env.close()


if __name__ == "__main__":
    main()