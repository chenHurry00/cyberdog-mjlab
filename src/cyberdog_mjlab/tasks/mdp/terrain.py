"""Rough 专用的地形相对高度、擦碰指标与图块边界。"""

import torch

from cyberdog_mjlab.robot import FOOT_RADIUS


def ray_heights(env, sensor_name):
    """返回传感器原点到地面的竖直高度和有效性，不把 miss 当地面。"""
    data = env.scene[sensor_name].data
    valid = (data.distances >= 0) & torch.isfinite(data.hit_pos_w).all(dim=-1)
    height = data.pos_w[:, 2:3] - data.hit_pos_w[..., 2]
    return torch.where(valid, height, 0.0), valid


def terrain_scan(env, sensor_name="terrain_scan", offset=0.25):
    height, valid = ray_heights(env, sensor_name)
    return torch.where(valid, height - offset, 1.0).clamp(-1.0, 1.0)


def base_height(env, sensor_name="base_terrain"):
    """躯干正下方小网格的有效平均高度；无有效命中时返回零。"""
    height, valid = ray_heights(env, sensor_name)
    return height.sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)


def base_height_error(env, target_height, std, sensor_name="base_terrain"):
    _, valid = ray_heights(env, sensor_name)
    error = ((base_height(env, sensor_name) - target_height) / std).square()
    return torch.where(valid.any(dim=-1), error, 0.0)


def foot_heights(env, sensor_names):
    """四足球心高度，顺序由配置显式指定，miss 使用有界填充值。"""
    values = []
    for name in sensor_names:
        height, valid = ray_heights(env, name)
        values.append(torch.where(valid, height, 1.0))
    return torch.cat(values, dim=-1)


def clearance_cost(env, sensor_names, asset_cfg, target_height, command_name):
    """按足底竖直间隙计算，仅对有效射线和运动指令计费。"""
    robot = env.scene[asset_cfg.name]
    speed = robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2].norm(dim=-1)
    costs = []
    for name in sensor_names:
        height, valid = ray_heights(env, name)
        costs.append(
            torch.where(valid, (height - FOOT_RADIUS - target_height).abs(), 0.0)
        )
    command = env.command_manager.get_command(command_name)
    active = command[:, :2].norm(dim=-1) + command[:, 2].abs() > 0.1
    return (torch.cat(costs, dim=-1) * speed).sum(dim=-1) * active


def calf_contact(env, sensor_name="calf_ground_touch"):
    return (env.scene[sensor_name].data.found > 0).float().mean(dim=-1)


def ray_miss_fraction(env, sensor_names):
    valid = torch.cat([ray_heights(env, name)[1] for name in sensor_names], dim=-1)
    return (~valid).float().mean(dim=-1)


def terrain_lost(env, sensor_name="base_terrain"):
    return ~ray_heights(env, sensor_name)[1].any(dim=-1)


def xy_tracking_error(env, command_name="twist"):
    command = env.command_manager.get_command(command_name)
    actual = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
    return (actual - command[:, :2]).norm(dim=-1)


def patch_boundary(env, margin=1.0):
    size = env.cfg.scene.terrain.terrain_generator.size
    extent = torch.tensor(size, device=env.device) * 0.5 - margin
    position = env.scene["robot"].data.root_link_pos_w[:, :2]
    return ((position - env.scene.env_origins[:, :2]).abs() > extent).any(dim=-1)
