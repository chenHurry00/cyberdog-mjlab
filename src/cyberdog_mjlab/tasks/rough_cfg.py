"""轻度 Rough 盲走；执行模型与 Flat 一致，地形真值只提供给 critic。"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.managers import TerminationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    RayCastSensorCfg,
)
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.heightfield_terrains import (
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
    BoxFlatTerrainCfg,
    BoxInvertedPyramidStairsTerrainCfg,
    BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.terrain_generator import TerrainGeometry

from cyberdog_mjlab.robot import LEG_NAMES
from cyberdog_mjlab.tasks import mdp
from cyberdog_mjlab.tasks.env_cfg import cyberdog2_flat_env_cfg
from cyberdog_mjlab.tasks.mdp import terrain
from cyberdog_mjlab.tasks.mdp.curriculums import terrain_level_mean, terrain_levels
from cyberdog_mjlab.tasks.rl_cfg import ppo_runner_cfg

FOOT_TERRAIN_SENSORS = tuple(f"foot_terrain_{leg}" for leg in LEG_NAMES)
TERRAIN_COLUMNS = (
    ("flat",) * 3
    + ("noise",) * 3
    + ("slope_down", "slope_up", "stairs_down", "stairs_up")
)


@dataclass(kw_only=True)
class SpawnPlatformNoiseCfg(HfRandomUniformTerrainCfg):
    """复用原生噪声生成器，只增加高度正确的中央安全平台。"""

    platform_width: float = 0.9

    def function(self, difficulty, spec, rng):
        output = super().function(difficulty, spec, rng)
        surface = output.geometries[0]
        # 双三次插值可能超出 noise_range；约束实际峰谷差，不放大首轮难度。
        surface.hfield.size[2] = self.noise_range[1] - self.noise_range[0]
        # 原生归一化 hfield 的实际 Z 是 geom.z + [0, hfield.size[2]]。
        top = float(surface.geom.pos[2] + surface.hfield.size[2])
        center = np.asarray(self.size) * 0.5
        platform = spec.body("terrain").add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.platform_width / 2, self.platform_width / 2, 0.02),
            pos=(center[0], center[1], top - 0.02),
        )
        output.geometries.append(TerrainGeometry(geom=platform))
        output.origin[2] = top
        return output


def rough_terrain_cfg():
    # 沿用 go2_mjlab origin/dev/moe 的10行课程与外圈地面，保留现有图块尺寸和难度上限。
    return TerrainGeneratorCfg(
        seed=42,
        size=(6.0, 6.0),
        num_rows=10,
        num_cols=10,
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        border_width=25.0,
        color_scheme="none",
        sub_terrains={
            "flat": BoxFlatTerrainCfg(proportion=0.3),
            "noise": SpawnPlatformNoiseCfg(
                proportion=0.3,
                noise_range=(-0.005, 0.005),
                noise_step=0.005,
                horizontal_scale=0.1,
                vertical_scale=0.005,
                downsampled_scale=0.2,
            ),
            "slope_down": HfPyramidSlopedTerrainCfg(
                proportion=0.1,
                slope_range=(math.tan(math.radians(5)), math.tan(math.radians(10))),
                platform_width=0.9,
            ),
            "slope_up": HfPyramidSlopedTerrainCfg(
                proportion=0.1,
                slope_range=(math.tan(math.radians(5)), math.tan(math.radians(10))),
                platform_width=0.9,
                inverted=True,
            ),
            "stairs_down": BoxPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.02, 0.05),
                step_width=0.3,
                platform_width=0.9,
            ),
            "stairs_up": BoxInvertedPyramidStairsTerrainCfg(
                proportion=0.1,
                step_height_range=(0.02, 0.05),
                step_width=0.3,
                platform_width=0.9,
            ),
        },
    )


def cyberdog2_rough_env_cfg(play=False):
    cfg = cyberdog2_flat_env_cfg(play)
    cfg.scene.num_envs = 1 if play else 2048
    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=rough_terrain_cfg(),
        max_init_terrain_level=0,
    )
    scans = tuple(
        RayCastSensorCfg(
            name=name,
            frame=ObjRef(type="body", name="trunk", entity="robot"),
            ray_alignment="yaw",
            pattern=GridPatternCfg(size=size, resolution=0.1),
            max_distance=2.0,
            include_geom_groups=(0,),
        )
        for name, size in (("terrain_scan", (1.6, 1.0)), ("base_terrain", (0.2, 0.2)))
    )
    feet = tuple(
        RayCastSensorCfg(
            name=name,
            frame=ObjRef(type="site", name=leg, entity="robot"),
            ray_alignment="world",
            pattern=GridPatternCfg(size=(0.0, 0.0)),
            max_distance=1.0,
            include_geom_groups=(0,),
        )
        for name, leg in zip(FOOT_TERRAIN_SENSORS, LEG_NAMES)
    )
    calf = ContactSensorCfg(
        name="calf_ground_touch",
        primary=ContactMatch(mode="geom", pattern=".*_calf_collision", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    cfg.scene.sensors = cfg.scene.sensors + scans + feet + (calf,)
    cfg.scene.sensors[1].primary.pattern = (
        "trunk_collision",
        "head.*_collision",
        ".*_hip_collision",
        ".*_thigh_collision",
    )
    cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(
        func=terrain.terrain_scan,
        scale=2.5,
    )
    cfg.observations["critic"].terms["foot_height"] = ObservationTermCfg(
        func=terrain.foot_heights,
        params={"sensor_names": FOOT_TERRAIN_SENSORS},
    )
    cfg.events["reset_base"].params = {
        "pose_range": {
            "x": (-0.04, 0.04),
            "y": (-0.04, 0.04),
            "yaw": (-math.pi, math.pi),
        },
        "velocity_range": {},
    }
    cfg.events["reset_robot_joints"] = EventTermCfg(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.02, 0.02), "velocity_range": (0.0, 0.0)},
    )
    if "push_robot" in cfg.events:
        # 从安全站姿开始；之后仍按 E5 的201步间隔覆盖速度。
        cfg.events["push_robot"].params = {"push_at_reset": False}
    cfg.rewards["base_height"].func = terrain.base_height_error
    cfg.rewards["base_height"].params["std"] = 0.05
    cfg.rewards["track_linear_velocity"].params["z_weight"] = 0.0
    cfg.rewards["foot_clearance"] = RewardTermCfg(
        func=terrain.clearance_cost,
        weight=-1.0,
        params={
            "sensor_names": FOOT_TERRAIN_SENSORS,
            "asset_cfg": SceneEntityCfg(
                "robot", site_names=LEG_NAMES, preserve_order=True
            ),
            "target_height": 0.04,
            "command_name": "twist",
        },
    )
    cfg.rewards["calf_contact"] = RewardTermCfg(func=terrain.calf_contact, weight=-1.0)
    cfg.terminations["terrain_lost"] = TerminationTermCfg(func=terrain.terrain_lost)
    if not play:
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
            func=terrain_levels, params={"command_name": "twist"}
        )
        for name in cfg.scene.terrain.terrain_generator.sub_terrains:
            cfg.curriculum[f"terrain_levels/{name}"] = CurriculumTermCfg(
                func=terrain_level_mean, params={"terrain_name": name}
            )
    cfg.metrics["base_height_m"].func = terrain.base_height
    cfg.metrics["calf_contact_fraction"] = MetricsTermCfg(func=terrain.calf_contact)
    cfg.metrics["xy_tracking_error_m_s"] = MetricsTermCfg(
        func=terrain.xy_tracking_error
    )
    cfg.metrics["terrain_ray_miss_fraction"] = MetricsTermCfg(
        func=terrain.ray_miss_fraction,
        params={
            "sensor_names": ("terrain_scan", "base_terrain") + FOOT_TERRAIN_SENSORS
        },
    )
    cfg.commands["twist"].ranges.lin_vel_x = (-0.3, 0.5)
    cfg.commands["twist"].ranges.lin_vel_y = (-0.2, 0.2)
    cfg.sim.njmax = 600
    cfg.sim.contact_sensor_maxmatch = 128
    return cfg


def rough_runner_cfg():
    cfg = ppo_runner_cfg()
    cfg.experiment_name = "cyberdog2_rough"
    cfg.algorithm.learning_rate = 3e-4
    return cfg
