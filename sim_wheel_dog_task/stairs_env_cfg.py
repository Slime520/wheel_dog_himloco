from __future__ import annotations
import copy, os
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.contrib.velocity.config.go1.rough_env_cfg import UnitreeGo1RoughEnvCfg
from .wheel_robot_cfg import get_wheel_dog_cfg, LEG_JOINT_ORDER, WHEEL_JOINT_ORDER, ALL_JOINT_ORDER
from .reward_cfg import RewardConfig, apply_reward_config
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from . import mdp as wheel_mdp

_VIEWER = os.environ.get("SIM_DOG_VIEWER", "")
_VIEWER_PRESETS = {
    "track": dict(origin_type="asset", origin_env_index=0, origin_track_path="robot", eye=(1.7, -1.8, 0.95), lookat=(0.0, 0.0, 0.25)),
}
def ang_vel_z_curriculum(
    env,
    env_ids,
    start_level: float = 6.0,
    end_level: float = 8.5,
    min_ang_vel: float = 0.15,
    max_ang_vel: float = 1.0,
) -> float:
    """当平均地形等级超过 start_level 后，随等级平滑放大转向角速度范围（单调递增）。"""
    avg_level = env.scene.terrain.terrain_levels.float().mean().item()
    cmd_term = env.command_manager.get_term("base_velocity")
    curr_max = abs(cmd_term.cfg.ranges.ang_vel_z[1])

    if avg_level >= start_level:
        ratio = min(1.0, (avg_level - start_level) / max(end_level - start_level, 1e-6))
        target = min_ang_vel + ratio * (max_ang_vel - min_ang_vel)
        new_max = max(curr_max, target)  # 只升不降，避免震荡
        cmd_term.cfg.ranges.ang_vel_z = (-new_max, new_max)
        return new_max
    return curr_max

@configclass
class WheelDogStairsEnvCfg(UnitreeGo1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = get_wheel_dog_cfg()

        # 地形：以楼梯为主，保留少量随机崎岖，开启课程学习
        tg = self.scene.terrain.terrain_generator
        tg.curriculum = True
        tg.num_rows = 10
        for k in ("boxes", "hf_pyramid_slope", "hf_pyramid_slope_inv"):
            tg.sub_terrains.pop(k, None)
        for k, prop in (("pyramid_stairs", 0.45), ("pyramid_stairs_inv", 0.40)):
            if k in tg.sub_terrains:
                tg.sub_terrains[k].proportion = prop
                tg.sub_terrains[k].step_height_range = (0.02, 0.16)
                tg.sub_terrains[k].step_width = 0.30
        if "random_rough" in tg.sub_terrains:
            tg.sub_terrains["random_rough"].proportion = 0.15

        # 传感器挂到轮足 USD 的 base_link 层级
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/base_link"
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/base_link(?:/[^/]+){0,4}"

        # 动作空间：12维腿部位置 + 4维轮子速度（与平地任务一致）
        self.actions.joint_pos.joint_names = LEG_JOINT_ORDER
        self.actions.joint_pos.preserve_order = True
        self.actions.joint_pos.scale = 0.5
        self.actions.joint_pos.clip = {".*": (-4.0, 4.0)}

        self.actions.joint_vel = base_mdp.JointVelocityActionCfg(
            asset_name="robot",
            joint_names=WHEEL_JOINT_ORDER,
            preserve_order=True,
            scale=10.0,
            use_default_offset=False,
        )

# 观测空间：HIMLoco 非对称架构
        if getattr(self.observations, "critic", None) is None:
            self.observations.critic = copy.deepcopy(self.observations.policy)
            self.observations.critic.enable_corruption = False

        # 先对齐关节维度（12腿位置 + 16全关节速度）
        for obs_group in (self.observations.policy, self.observations.critic):
            if getattr(obs_group, "joint_pos", None) is not None:
                obs_group.joint_pos.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LEG_JOINT_ORDER, preserve_order=True)
            if getattr(obs_group, "joint_vel", None) is not None:
                obs_group.joint_vel.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=ALL_JOINT_ORDER, preserve_order=True)

        # 盲狗 Actor 剔除线速度真值与高度图
        if getattr(self.observations.policy, "base_lin_vel", None) is not None:
            self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None

        # 1) 单帧本体感知 o_t（用于 Actor 拼接 & 下一帧 o_{t+1} 对比学习目标）
        self.observations.one_step_obs = copy.deepcopy(self.observations.policy)
        self.observations.one_step_obs.history_length = 0

        # 2) 6 帧历史本体感知 o_t^H（送入 HIM Estimator）
        self.observations.policy.history_length = 6
        self.observations.policy.flatten_history_dim = True

        # 终止与随机化 body_names 对齐
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base_link"
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_link"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base_link"
        self.events.base_com.params["asset_cfg"].body_names = "base_link"
        self.terminations.unsafe_state = TerminationTermCfg(
            func=wheel_mdp.unsafe_state_termination,
            params={"velocity_threshold": 25.0, "angular_threshold": 25.0},
        )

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

        # 速度指令：保持轮足非完整约束（锁定 lin_vel_y）
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.ranges.lin_vel_x = (-0.8, 1.2)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.15, 0.15)
        # 挂载转向角速度课程：等平均地形等级 >= 6.0 后逐步放开到 ±1.0
        self.curriculum.ang_vel_z_max = CurrTerm(
            func=ang_vel_z_curriculum,
            params={
                "start_level": 4.5,
                "end_level": 8.5,
                "min_ang_vel": 0.15,
                "max_ang_vel": 1.0,
            },
        )

        stairs_rew = RewardConfig(
            lin_vel_z=-0.2,            # 原 -2.0：大幅放松，允许机身爬升/下降
            orientation=-0.5,          # 原 -2.5：允许机身随楼梯坡度俯仰
            wheel_contact=0.0,         # 原 0.30：楼梯上必须抬腿，直接关掉
            leg_joint_deviation=-0.05, # 原 -0.35：大幅放松，允许大角度抬腿跨步
            leg_dof_vel=-2.0e-4,       # 原 -1.0e-3：允许腿部快速抬起
            undesired_contacts=-1.0,   # 原 -5.0：先降权重，避免小腿蹭台阶直接吓退
            wheel_lateral_slip=-0.25,   # 原 -1.5：稍微放松
            tracking_lin_vel=3.0,
            tracking_ang_vel = 1.5,
        )
        apply_reward_config(self.rewards, stairs_rew)
        WHEEL_BODY_ORDER = ["FL_.*wheel.*", "FR_.*wheel.*", "BL_.*wheel.*", "BR_.*wheel.*"]

        self.rewards.wheel_stumble = RewTerm(
            func=wheel_mdp.wheel_stumble,
            weight=-2.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_ORDER, preserve_order=True), "ratio": 1.35},
        )

        self.rewards.flat_wheel_contact = RewTerm(
            func=wheel_mdp.flat_wheel_contact,
            weight=0.6,  # 从 1.0 略降，防止平地接触分压过低速前进动机
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_ORDER, preserve_order=True),
                "height_scanner_cfg": SceneEntityCfg("height_scanner"),
                "flat_height_range": 0.03,
            },
        )

        self.rewards.flat_leg_deviation = RewTerm(
            func=wheel_mdp.flat_leg_deviation_l1,
            weight=-0.35,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_thigh_joint", ".*_calf_joint"]),
                "height_scanner_cfg": SceneEntityCfg("height_scanner"),
                "flat_height_range": 0.03,
            },
        )

        self.rewards.velocity_stall = RewTerm(
            func=wheel_mdp.velocity_stall_penalty,
            weight=-1.5,  # 低速卡死直接扣 1.5 分，逼迫抬腿脱困
            params={
                "command_name": "base_velocity",
                "min_cmd": 0.15,
                "progress_ratio": 0.4,
                "grace_steps": 25,
            },
        )

        self.rewards.hip_deviation = RewTerm(
            func=base_mdp.joint_deviation_l1,
            weight=-0.6,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")},
        )

        self.rewards.wheel_spacing = RewTerm(
            func=wheel_mdp.wheel_spacing_penalty,
            weight=-4.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_ORDER, preserve_order=True),
                "min_y": 0.26,  # 务必先核对默认站姿左右轮距，取其 85%
                "min_x": 0.40,  # 务必先核对默认站姿前后轴距，取其 80%
            },
        )
        # 楼梯地形上用高度扫描器把目标高度修正到脚下地形
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.base_height_l2.weight = -1.0  # 原 -2.5：楼梯上脚下高度跳变大，别罚太狠
        
        if os.environ.get("SIM_DOG_PHYSICS", "newton_mjwarp") == "newton_mjwarp":
            # 楼梯场景轮子/腿会同时撞击台阶棱边，接触约束远多于平地：
            # 容量和迭代次数沿用 Go1 rough 预设（njmax=1000/nconmax=300），
            # 迭代不够时 mjwarp 会报 "solver iterations limit reached" 并可能产生 NaN。
            solver_cfg = self.sim.physics.newton_mjwarp.solver_cfg
            solver_cfg.njmax = 1000
            solver_cfg.nconmax = 300
            solver_cfg.iterations = 200
            self.sim.physics.default = self.sim.physics.newton_mjwarp

        if _VIEWER in _VIEWER_PRESETS:
            for k, v in _VIEWER_PRESETS[_VIEWER].items():
                setattr(self.viewer, k, v)
