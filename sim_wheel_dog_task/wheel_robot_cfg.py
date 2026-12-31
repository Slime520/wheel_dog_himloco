from __future__ import annotations
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# assets 位于项目根目录（本包目录的上一级）
USD_PATH = str(
    Path(__file__).resolve().parents[1]
    / "assets/robots/zero/zero.usda"
)

LEG_JOINT_ORDER = [
    "FL_hip_joint", "FR_hip_joint", "BL_hip_joint", "BR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "BL_thigh_joint", "BR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "BL_calf_joint", "BR_calf_joint",
]

WHEEL_JOINT_ORDER = [
    "FL_wheel_joint", "FR_wheel_joint", "BL_wheel_joint", "BR_wheel_joint",
]

ALL_JOINT_ORDER = LEG_JOINT_ORDER + WHEEL_JOINT_ORDER


def get_wheel_dog_cfg() -> ArticulationCfg:
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.32),
            joint_pos={".*_hip_joint": 0.0, "FL_thigh_joint": 0.12, "BR_thigh_joint": 0.12, "FR_thigh_joint": -0.12, 
                       "BL_thigh_joint": -0.12, "FL_calf_joint": 0.88, "BR_calf_joint":  0.88, "FR_calf_joint": -0.88, "BL_calf_joint": -0.88, ".*_wheel_joint": 0.0},
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.95,
        actuators={
            # 12个腿部关节：位置控制（对齐当前 Isaac Lab 字段名 actuator_effort_limit）
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
                actuator_effort_limit=34.4,
                actuator_velocity_limit=30.0,
                stiffness=60.0,
                damping=1.5,
                armature=0.01,
            ),
            # 4个轮毂关节：纯速度控制，stiffness 必须严格为 0.0
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*_wheel_joint"],
                actuator_effort_limit=5.0,
                actuator_velocity_limit=10.0,
                stiffness=0.0,
                damping=0.8,
                armature=0.015,
            ),
        },
    )
