"""复用MJLab升降级、MoE分地形日志与Gym初次重置保护。"""

import numpy as np
import torch
from mjlab.tasks.velocity.mdp.curriculums import terrain_levels_vel


def terrain_levels(env, env_ids, command_name):
    """沿用Gym的初次重置保护，实际回合完全交给MJLab原生升降级。"""
    if env_ids is None or isinstance(env_ids, slice):
        rows = slice(None) if env_ids is None else env_ids
        env_ids = torch.arange(env.num_envs, device=env.device)[rows]
    completed = env_ids[env.episode_length_buf[env_ids] > 0]
    if completed.numel():
        return terrain_levels_vel(env, completed, command_name)
    return env.scene.terrain.terrain_levels.float().mean()


class terrain_level_mean:
    """只记录等级；唯一的升降级由 MJLab 原生 terrain_levels_vel 执行。"""

    def __init__(self, cfg, env):
        terrain = env.scene.terrain
        generator = terrain.cfg.terrain_generator
        proportions = np.array(
            [sub.proportion for sub in generator.sub_terrains.values()]
        )
        cumulative = np.cumsum(proportions / proportions.sum())
        indices = np.searchsorted(
            cumulative,
            np.arange(generator.num_cols) / generator.num_cols + 0.001,
            side="right",
        )
        type_index = tuple(generator.sub_terrains).index(cfg.params["terrain_name"])
        self.columns = torch.tensor(
            np.flatnonzero(indices == type_index),
            device=terrain.terrain_types.device,
        )

    def __call__(self, env, env_ids, terrain_name):
        del env_ids, terrain_name
        terrain = env.scene.terrain
        mask = torch.isin(terrain.terrain_types, self.columns)
        if not mask.any():
            return None
        return terrain.terrain_levels[mask].float().mean()
