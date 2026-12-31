from __future__ import annotations
import torch
from typing import TYPE_CHECKING
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_small_cmd = (torch.norm(cmd[:, :2], dim=1) < command_threshold) & (torch.abs(cmd[:, 2]) < command_threshold)
    deviation = torch.sum(torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1)
    return deviation * is_small_cmd.float()

def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(body_vel.norm(dim=-1) * contacts.float(), dim=1)

def foot_clearance(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_threshold: float = 0.06,
) -> torch.Tensor:
    """速度门控摆动惩罚：仅在摆动且水平移动时惩罚离地不足，防止长期举腿刷分。"""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    clearance = foot_z - torch.min(foot_z, dim=1, keepdim=True)[0]
    foot_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    err = torch.clamp(target_height - clearance, min=0.0)
    cmd = env.command_manager.get_command(command_name)
    moving = ((torch.norm(cmd[:, :2], dim=1) >= command_threshold) | (torch.abs(cmd[:, 2]) >= command_threshold)).float()
    return torch.sum(torch.square(err) * foot_vel_xy, dim=1) * moving

def swing_calf_tuck(
    env: ManagerBasedRLEnv,
    target_calf_angle: float,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    command_threshold: float = 0.06,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    in_swing = (~contacts).float()
    calf_pos = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    err = torch.clamp(calf_pos - target_calf_angle, min=0.0)
    cmd = env.command_manager.get_command(command_name)
    moving = ((torch.norm(cmd[:, :2], dim=1) >= command_threshold) | (torch.abs(cmd[:, 2]) >= command_threshold)).float()
    return torch.sum(torch.square(err) * in_swing, dim=1) * moving

def trot_contact_sync(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    command_threshold: float = 0.06,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    c = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    diag1 = (c[:, 0] == c[:, 3]).float()
    diag2 = (c[:, 1] == c[:, 2]).float()
    anti = (c[:, 0] != c[:, 1]).float()
    cmd = env.command_manager.get_command(command_name)
    moving = ((torch.norm(cmd[:, :2], dim=1) >= command_threshold) | (torch.abs(cmd[:, 2]) >= command_threshold)).float()
    return 0.5 * (diag1 + diag2) * anti * moving


# ==============================================================================
# 轮足机器人专用奖励项 (Wheel-Legged Rewards)
# ==============================================================================
from isaaclab.utils.math import quat_apply_inverse as _quat_apply_inverse


def wheel_lateral_slip_penalty(
    env,
    sensor_cfg,
    asset_cfg,
):
    """仅惩罚轮子触地时沿轮轴方向（局部Y轴）的侧向滑动速度，允许局部X轴正常滚动。"""
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]

    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1.0

    wheel_lin_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
    wheel_quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids, :]

    wheel_lin_vel_b = _quat_apply_inverse(wheel_quat_w, wheel_lin_vel_w)
    lateral_vel = wheel_lin_vel_b[..., 1]  # URDF 中轮子旋转轴为局部 Y 轴

    cmd = env.command_manager.get_command("base_velocity")
    straight_weight = torch.exp(-3.0 * torch.abs(cmd[:, 2]))
    return torch.sum(torch.square(lateral_vel) * is_contact, dim=1) * straight_weight


def wheel_ground_contact_reward(
    env,
    sensor_cfg,
):
    """平地巡航时鼓励4个轮子保持贴地接触，防止单轮悬空打转。"""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > 1.0
    return torch.sum(is_contact.float(), dim=1) / float(len(sensor_cfg.body_ids))

def unsafe_state_termination(
    env,
    velocity_threshold: float = 25.0,
    angular_threshold: float = 25.0,
) -> torch.Tensor:
    """在状态发散到 NaN 之前终止该环境，避免单个 env 污染整批 rollout。"""
    data = env.scene["robot"].data
    finite = (
        torch.isfinite(data.root_lin_vel_w).all(dim=1)
        & torch.isfinite(data.root_ang_vel_w).all(dim=1)
        & torch.isfinite(data.root_quat_w).all(dim=1)
        & torch.isfinite(data.joint_pos).all(dim=1)
        & torch.isfinite(data.joint_vel).all(dim=1)
    )
    quat_norm = data.root_quat_w.norm(dim=1)
    bad_quat = (quat_norm < 0.5) | (quat_norm > 1.5)
    too_fast = (data.root_lin_vel_w.norm(dim=1) > velocity_threshold) | (
        data.root_ang_vel_w.norm(dim=1) > angular_threshold
    )
    return (~finite) | bad_quat | too_fast

def _to_torch(x: torch.Tensor):
    return x.torch if hasattr(x, "torch") else x


def _is_flat_terrain(
    env,
    height_scanner_cfg: SceneEntityCfg,
    flat_height_range: float = 0.03,
) -> torch.Tensor:
    """用扫描框内高度极差 (max - min) 判定平地，扫到台阶边缘即立刻解除平地约束。"""
    scanner = env.scene.sensors[height_scanner_cfg.name]
    heights_z = _to_torch(scanner.data.ray_hits_w)[..., 2]
    finite = torch.isfinite(heights_z)
    z_for_max = torch.where(finite, heights_z, torch.full_like(heights_z, -1e6))
    z_for_min = torch.where(finite, heights_z, torch.full_like(heights_z, 1e6))
    has_valid = finite.any(dim=-1)
    height_range = z_for_max.max(dim=-1).values - z_for_min.min(dim=-1).values
    return (has_valid & (height_range < flat_height_range)).float()


def flat_wheel_contact(
    env,
    sensor_cfg: SceneEntityCfg,
    height_scanner_cfg: SceneEntityCfg,
    flat_height_range: float = 0.03,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """仅在脚下完全平坦时奖励四轮着地。"""
    is_flat = _is_flat_terrain(env, height_scanner_cfg, flat_height_range)
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    net_forces_hist = _to_torch(contact_sensor.data.net_forces_w_history)
    max_forces = torch.max(
        torch.norm(net_forces_hist[:, :, sensor_cfg.body_ids, :], dim=-1), dim=1
    )[0]
    contact_ratio = (max_forces > force_threshold).float().mean(dim=-1)
    return is_flat * contact_ratio


def flat_leg_deviation_l1(
    env,
    asset_cfg: SceneEntityCfg,
    height_scanner_cfg: SceneEntityCfg,
    flat_height_range: float = 0.03,
) -> torch.Tensor:
    """仅在脚下完全平坦时加重腿部关节偏离默认站姿的惩罚。"""
    is_flat = _is_flat_terrain(env, height_scanner_cfg, flat_height_range)
    asset = env.scene[asset_cfg.name]
    q = _to_torch(asset.data.joint_pos)[:, asset_cfg.joint_ids]
    q0 = _to_torch(asset.data.default_joint_pos)[:, asset_cfg.joint_ids]
    return is_flat * torch.sum(torch.abs(q - q0), dim=-1)


def velocity_stall_penalty(
    env,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_cmd: float = 0.15,
    progress_ratio: float = 0.4,
    grace_steps: int = 25,
) -> torch.Tensor:
    """相对速度卡死惩罚：打破低速指令下顶着台阶不动也能混高分的漏洞。"""
    cmd = env.command_manager.get_command(command_name)[:, :2]
    cmd_speed = torch.norm(cmd, dim=-1)
    vel = _to_torch(env.scene[asset_cfg.name].data.root_lin_vel_b)[:, :2]

    cmd_dir = cmd / cmd_speed.clamp(min=1e-6).unsqueeze(-1)
    proj_vel = torch.sum(vel * cmd_dir, dim=-1)

    target_min_vel = (progress_ratio * cmd_speed).clamp(min=1e-6)
    deficit = torch.clamp(1.0 - proj_vel / target_min_vel, min=0.0, max=1.0)
    after_grace = (env.episode_length_buf > grace_steps).float()
    return deficit * (cmd_speed > min_cmd).float() * after_grace


def wheel_spacing_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    min_y: float = 0.24,
    min_x: float = 0.32,
) -> torch.Tensor:
    """在机身坐标系下同时惩罚左右轮间距(< min_y)和前后轮间距(< min_x)。
    要求 asset_cfg.body_names 严格按 [FL, FR, BL, BR] 顺序且 preserve_order=True。
    默认机身 +X 向前、+Y 向左；带符号计算可同时防止左右或前后腿交叉。
    """
    assert len(asset_cfg.body_ids) == 4, f"Expected 4 wheel bodies, got {len(asset_cfg.body_ids)}"
    robot = env.scene[asset_cfg.name]
    pos_w = _to_torch(robot.data.body_pos_w)[:, asset_cfg.body_ids, :]  # [FL, FR, BL, BR]
    root_quat = _to_torch(robot.data.root_quat_w)

    # 横向间距（左 - 右）
    front_y = _quat_apply_inverse(root_quat, pos_w[:, 0] - pos_w[:, 1])[:, 1]
    back_y = _quat_apply_inverse(root_quat, pos_w[:, 2] - pos_w[:, 3])[:, 1]
    pen_y = torch.clamp(min_y - front_y, min=0.0) + torch.clamp(min_y - back_y, min=0.0)

    # 纵向间距（前 - 后）
    left_x = _quat_apply_inverse(root_quat, pos_w[:, 0] - pos_w[:, 2])[:, 0]
    right_x = _quat_apply_inverse(root_quat, pos_w[:, 1] - pos_w[:, 3])[:, 0]
    pen_x = torch.clamp(min_x - left_x, min=0.0) + torch.clamp(min_x - right_x, min=0.0)

    return pen_y + pen_x


def wheel_stumble(env, sensor_cfg: SceneEntityCfg, ratio: float = 1.35) -> torch.Tensor:
    """惩罚轮子水平撞击台阶立面（ratio > 最大静摩擦系数 1.2，避免平地误触）。"""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = _to_torch(contact_sensor.data.net_forces_w)[:, sensor_cfg.body_ids, :]
    force_xy = torch.norm(forces[:, :, :2], dim=-1)
    force_z = torch.abs(forces[:, :, 2])
    stumble = (force_xy > ratio * force_z) & (force_xy > 5.0)
    return stumble.any(dim=-1).float()
