import gymnasium as gym

def register():
    task_id = "IsaacContrib-Velocity-Flat-WheelDog-v0"
    if task_id not in gym.registry:
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "sim_wheel_dog_task.env_cfg:WheelDogFlatEnvCfg",
                "rsl_rl_cfg_entry_point": "sim_wheel_dog_task.agents:WheelDogFlatPPORunnerCfg",
            },
        )

def register_stairs():
    task_id = "IsaacContrib-Velocity-Stairs-SimDog-v0"
    if task_id not in gym.registry:
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "sim_wheel_dog_task.stairs_env_cfg:WheelDogStairsEnvCfg",
                "rsl_rl_cfg_entry_point": "sim_wheel_dog_task.agents:WheelDogStairsPPORunnerCfg",
            },
        )
