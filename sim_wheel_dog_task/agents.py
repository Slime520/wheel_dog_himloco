from isaaclab.utils import configclass
from isaaclab_tasks.contrib.velocity.config.go1.agents.rsl_rl_ppo_cfg import (
    UnitreeGo1FlatPPORunnerCfg,
    UnitreeGo1RoughPPORunnerCfg,
)

@configclass
class WheelDogStairsPPORunnerCfg(UnitreeGo1RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "wheel_dog_stairs_mjwarp"
        self.max_iterations = 4000
        self.save_interval = 100
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}

@configclass
class WheelDogFlatPPORunnerCfg(UnitreeGo1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "wheel_dog_mjwarp_v1"
        self.max_iterations = 1500
        self.num_steps_per_env = 48
        self.save_interval = 100
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        if hasattr(self, "policy") and hasattr(self.policy, "actor_obs_normalization"):
            self.policy.actor_obs_normalization = False
            self.policy.critic_obs_normalization = False
            