from __future__ import annotations
from dataclasses import dataclass
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from . import mdp

@dataclass
class RewardConfig:
    tracking_lin_vel: float = 2.0
    tracking_ang_vel: float = 2.0
    lin_vel_z: float = -2.0
    ang_vel_xy: float = -0.35
    orientation: float = -2.5
    leg_torques: float = -2.0e-5
    wheel_torques: float = -2.0e-7
    leg_dof_vel: float = -1.0e-3
    dof_acc: float = -1.0e-6
    action_rate: float = -0.01
    undesired_contacts: float = -5.0
    base_height: float = -2.5
    base_height_target: float = 0.35
    dof_pos_limits: float = -10.0
    termination_penalty: float = -100.0
    wheel_lateral_slip: float = -1.5
    wheel_contact: float = 0.30
    leg_joint_deviation: float = -0.35


def apply_reward_config(rewards, cfg: RewardConfig):
    # 1. 速度追踪
    rewards.track_lin_vel_xy_exp.weight = cfg.tracking_lin_vel
    rewards.track_ang_vel_z_exp.weight = cfg.tracking_ang_vel

    # 2. 机身稳定
    rewards.lin_vel_z_l2.weight = cfg.lin_vel_z
    rewards.ang_vel_xy_l2.weight = cfg.ang_vel_xy
    rewards.flat_orientation_l2.weight = cfg.orientation
    rewards.dof_acc_l2.weight = cfg.dof_acc
    rewards.action_rate_l2.weight = cfg.action_rate
    rewards.dof_pos_limits.weight = cfg.dof_pos_limits
    rewards.dof_pos_limits.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
    )

    # 禁用父类 UnitreeGo1FlatEnvCfg 自带的纯腿式踏步与滑动惩罚
    if getattr(rewards, "feet_air_time", None) is not None:
        rewards.feet_air_time = None
    if getattr(rewards, "feet_slide", None) is not None:
        rewards.feet_slide = None

    # 3. 拆分腿部与轮子力矩/速度惩罚（鼓励优先用轮子驱动）
    rewards.dof_torques_l2.weight = cfg.leg_torques
    rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
    )
    rewards.wheel_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=cfg.wheel_torques,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_wheel_joint"])},
    )
    rewards.dof_vel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=cfg.leg_dof_vel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
    )

    # 4. 轮足专用奖励：惩罚侧向搓地，鼓励四轮贴地滚动
    rewards.wheel_lateral_slip = RewTerm(
        func=mdp.wheel_lateral_slip_penalty,
        weight=cfg.wheel_lateral_slip,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel_link"),
        },
    )
    rewards.wheel_contact = RewTerm(
        func=mdp.wheel_ground_contact_reward,
        weight=cfg.wheel_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel_link")},
    )

    # 5. 约束12个腿部关节保持对称支撑，防止劈叉
    rewards.leg_joint_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=cfg.leg_joint_deviation,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
    )

    # 6. 站高与安全惩罚
    rewards.base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=cfg.base_height,
        params={"target_height": cfg.base_height_target, "asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
    )
    rewards.undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=cfg.undesired_contacts,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_hip_link", ".*_thigh_link", ".*_calf_link"]), "threshold": 1.0},
    )
    rewards.is_terminated = RewTerm(func=mdp.is_terminated, weight=cfg.termination_penalty)
