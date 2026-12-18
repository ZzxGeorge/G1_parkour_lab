# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to define rewards for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.RewardTermCfg` object to
specify the reward function and its parameters.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_air_time_positive_biped(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def track_lin_vel_xy_yaw_frame_exp(
    env, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) in the gravity aligned robot frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) in world frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def stand_still(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    dof_error = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)

    return (
        dof_error
        * (torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) < 0.1)
        * (torch.abs(env.command_manager.get_command(command_name)[:, 2]) < 0.1)
    )


def foot_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward a moving swing foot at the target height above its supporting foot.

    The robot and contact sensor body IDs must refer to the same two feet in the
    same order. Zero commands, double support, and flight receive no reward.
    """
    asset = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    foot_pos_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    foot_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]

    in_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    in_air = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids] > 0.0
    single_support = in_contact.sum(dim=1) == 1
    swing_foot = in_air & ~in_contact

    support_height = (foot_pos_z * in_contact).sum(dim=1, keepdim=True)
    clearance = foot_pos_z - support_height
    height_reward = torch.exp(-torch.square((clearance - target_height) / std))

    support_vel_xy = (foot_vel_xy * in_contact.unsqueeze(-1)).sum(dim=1, keepdim=True)
    swing_speed = torch.norm(foot_vel_xy - support_vel_xy, dim=-1)
    speed_reward = torch.tanh(tanh_mult * swing_speed)

    moving_command = torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    reward = (height_reward * speed_reward * swing_foot).sum(dim=1)
    return reward * single_support * moving_command


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float, # 一个完整的步态周期的时间
    offset: list[float], # 每只脚在步态周期中的相位
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5, # 支撑相位占空比。即在一个步态周期之内，每只脚在地上停留的时间比例
    command_name=None, # 速度指令
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    # is_contact 是用来判断脚触地与否的 bool 值，如果传感器值大于 0（触地时间超过 0），则返回 1，表示触地

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    # 计算此时全局的时间相位值
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase) # 分别计算两只脚各自应该在的相位
    leg_phase = torch.cat(phases, dim=-1) # 拼接成一个列表

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    # 初始化一个全零向量，用于后续方便写奖励
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold # 判断是否应该和地面接触
        reward += ~(is_stance ^ is_contact[:, i]) # 状态正确，正奖励；错误没有奖励。用了异或取反

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1) # 取出指令速度的 l2 范数
        reward *= cmd_norm > 0.1 # 只有速度比 0.1 高才会有步态奖励这一项，否则不计
    return reward


def feet_flat_on_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    std: float = 0.35,
) -> torch.Tensor:
    """Reward level feet during contact, without constraining swing-foot orientation.

    The foot-frame gravity's horizontal components measure roll/pitch tilt and
    are invariant to heading. The reward is averaged over contacting feet so
    double support does not earn more than single support.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0

    robot = env.scene[asset_cfg.name]
    foot_quat_w = robot.data.body_link_quat_w[:, asset_cfg.body_ids]
    gravity_w = torch.zeros_like(foot_quat_w[..., :3])
    gravity_w[..., 2] = -1.0
    gravity_foot = quat_apply_inverse(foot_quat_w.reshape(-1, 4), gravity_w.reshape(-1, 3))
    tilt_error = gravity_foot.reshape(*foot_quat_w.shape[:-1], 3)[..., :2].square().sum(dim=-1)
    flatness = torch.exp(-tilt_error / std**2)

    reward = (flatness * in_contact.float()).sum(dim=1) / in_contact.sum(dim=1).clamp(min=1)
    moving = torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    return reward * moving.float()


def base_height_l2_loco(
    env: ManagerBasedRLEnv,
    target_height: float,
    command_name = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalize asset height from its target using L2 squared kernel.

    Note:
        For flat terrain, target height is in the world frame. For rough terrain,
        sensor readings can adjust the target height to account for the terrain.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    if sensor_cfg is not None: # 传感器用于感知地形高度。None 则表示为平地
        sensor: RayCaster = env.scene[sensor_cfg.name]
        # Adjust the target height using the sensor data
        adjusted_target_height = target_height + torch.mean(sensor.data.ray_hits_w[..., 2], dim=1)
        # 如果不是平地就根据传感器感知到的地形高度去动态调整 target_height
    else:
        # Use the provided target height directly for flat terrain
        adjusted_target_height = target_height # 是平地就无需调整
    # Compute the L2 squared penalty
    penalty = torch.square(asset.data.root_pos_w[:, 2] - adjusted_target_height)

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        penalty *= cmd_norm > 0.1
    return penalty
