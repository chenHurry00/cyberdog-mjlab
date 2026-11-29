"""原生事件未覆盖的电机采样与 MoE 重置/推扰语义。"""

import torch
from mjlab.actuator.delayed_actuator import DelayedActuator

from cyberdog_mjlab.actuators.cyberdog_motor import CyberDogMotorActuator


def motor_strength(env, env_ids, strength_range=(0.8, 1.2)):
    """按环境和关节直接采样，重复 reset 不累计缩放。"""
    rows = slice(None) if env_ids is None else env_ids
    for actuator in env.scene["robot"].actuators:
        motor = (
            actuator.base_actuator
            if isinstance(actuator, DelayedActuator)
            else actuator
        )
        if not isinstance(motor, CyberDogMotorActuator):
            raise TypeError("电机强度事件要求 CyberDogMotorActuator")
        values = motor.motor_strength[rows].clone().uniform_(*strength_range)
        motor.motor_strength[rows] = values


def reset_joints_scaled(env, env_ids, scale_range=(0.5, 1.5)):
    """从默认站姿独立缩放关节角，速度归零，不累计缩放。"""
    robot = env.scene["robot"]
    default = robot.data.default_joint_pos[env_ids]
    position = default * torch.empty_like(default).uniform_(*scale_range)
    robot.write_joint_state_to_sim(
        position, torch.zeros_like(position), env_ids=env_ids
    )


def push_by_episode_step(
    env,
    env_ids,
    interval_steps=201,
    max_vel_xy=0.4,
    max_ang_vel=0.6,
    push_at_reset=True,
):
    """按回合计时覆盖 XY 和角速度；与 E5 一样包含重置后的第 0 步。"""
    ids = (env.episode_length_buf % interval_steps == 0).nonzero().flatten()
    if not push_at_reset:
        ids = ids[env.episode_length_buf[ids] > 0]
    if env_ids is not None:
        ids = ids[torch.isin(ids, env_ids)]
    if ids.numel() == 0:
        return
    robot = env.scene["robot"]
    velocity = robot.data.root_link_vel_w[ids].clone()
    velocity[:, :2].uniform_(-max_vel_xy, max_vel_xy)
    velocity[:, 3:].uniform_(-max_ang_vel, max_ang_vel)
    robot.write_root_link_velocity_to_sim(velocity, env_ids=ids)
