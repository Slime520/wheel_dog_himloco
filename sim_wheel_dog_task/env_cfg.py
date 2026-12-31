from __future__ import annotations
import copy, os
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.contrib.velocity.config.go1.flat_env_cfg import UnitreeGo1FlatEnvCfg
from .wheel_robot_cfg import get_wheel_dog_cfg, LEG_JOINT_ORDER, WHEEL_JOINT_ORDER, ALL_JOINT_ORDER
from .reward_cfg import RewardConfig, apply_reward_config

_VIEWER = os.environ.get("SIM_DOG_VIEWER", "")
_VIEWER_PRESETS = {
    "track": dict(origin_type="asset", origin_env_index=0, origin_track_path="robot", eye=(1.7, -1.8, 0.95), lookat=(0.0, 0.0, 0.25)),
}


@configclass
class WheelDogFlatEnvCfg(UnitreeGo1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = get_wheel_dog_cfg()

        # 动作空间：12维腿部位置 + 4维轮子速度（总计 16 维）
        self.actions.joint_pos.joint_names = LEG_JOINT_ORDER
        self.actions.joint_pos.preserve_order = True
        self.actions.joint_pos.scale = 0.25
        self.actions.joint_pos.clip = {".*": (-2.0, 2.0)}

        self.actions.joint_vel = base_mdp.JointVelocityActionCfg(
            asset_name="robot",
            joint_names=WHEEL_JOINT_ORDER,
            preserve_order=True,
            scale=10.0,  # 对应 URDF 轮子最大转速 10 rad/s
            use_default_offset=False,
        )

        # 观测空间：HIMLoco 非对称架构
        if getattr(self.observations, "critic", None) is None:
            self.observations.critic = copy.deepcopy(self.observations.policy)
            self.observations.critic.enable_corruption = False

        for obs_group in (self.observations.policy, self.observations.critic):
            if getattr(obs_group, "joint_pos", None) is not None:
                obs_group.joint_pos.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LEG_JOINT_ORDER, preserve_order=True)
            if getattr(obs_group, "joint_vel", None) is not None:
                obs_group.joint_vel.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=ALL_JOINT_ORDER, preserve_order=True)

        if getattr(self.observations.policy, "base_lin_vel", None) is not None:
            self.observations.policy.base_lin_vel = None
        if getattr(self.observations.policy, "height_scan", None) is not None:
            self.observations.policy.height_scan = None

        self.observations.one_step_obs = copy.deepcopy(self.observations.policy)
        self.observations.one_step_obs.history_length = 0

        self.observations.policy.history_length = 6
        self.observations.policy.flatten_history_dim = True

        # 终止与随机化 body_names 对齐
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base_link"
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_link"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base_link"
        self.events.base_com.params["asset_cfg"].body_names = "base_link"

        self.events.actuator_gains = EventTerm(
            func=base_mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.85, 1.15),
                "damping_distribution_params": (0.85, 1.15),
                "operation": "scale",
                "distribution": "uniform",
            },
        )
        if getattr(self.events, "physics_material", None) is not None:
            self.events.physics_material.params["static_friction_range"] = (0.5, 1.2)
            self.events.physics_material.params["dynamic_friction_range"] = (0.4, 1.0)
        if getattr(self.events, "push_robot", None) is not None:
            self.events.push_robot.interval_range_s = (6.0, 10.0)
            self.events.push_robot.params["velocity_range"] = {"x": (-0.45, 0.45), "y": (-0.4, 0.4)}

        # 速度指令：迁移初期锁定 lin_vel_y = 0（轮足非完整约束，禁止直接横移）
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        apply_reward_config(self.rewards, RewardConfig())

        # 关键：wheel_link 在 base_link 下第 4 层，深度必须设为 {0,4}
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/base_link(?:/[^/]+){0,4}"
        if os.environ.get("SIM_DOG_PHYSICS", "newton_mjwarp") == "newton_mjwarp":
            self.sim.physics.newton_mjwarp.solver_cfg.njmax = 160
            self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 64
            self.sim.physics.default = self.sim.physics.newton_mjwarp

        if _VIEWER in _VIEWER_PRESETS:
            for k, v in _VIEWER_PRESETS[_VIEWER].items():
                setattr(self.viewer, k, v)
