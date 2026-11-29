"""Rough 的高度语义、出生平台与配置恢复回归。"""

# ruff: noqa: E402

import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import mujoco
import numpy as np
import torch
from mjlab.managers import TerminationTermCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.mdp.curriculums import terrain_levels_vel
from mjlab.terrains.terrain_entity import TerrainEntity
from mjlab.terrains.terrain_generator import TerrainGenerator
from mjlab.utils.os import dump_yaml

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.robot import FOOT_RADIUS
from cyberdog_mjlab.tasks.checkpoint_config import load_checkpoint_config
from cyberdog_mjlab.tasks.mdp import terrain
from cyberdog_mjlab.tasks.mdp.curriculums import terrain_level_mean, terrain_levels
from cyberdog_mjlab.tasks.mdp.rewards import track_linear_velocity
from cyberdog_mjlab.tasks.rough_cfg import FOOT_TERRAIN_SENSORS, TERRAIN_COLUMNS


def ray_sensor(z, ground, miss=False):
    return SimpleNamespace(
        data=SimpleNamespace(
            pos_w=torch.tensor([[0.0, 0.0, z]]),
            hit_pos_w=torch.tensor([[[0.0, 0.0, ground]]]),
            distances=torch.tensor([[-1.0 if miss else z - ground]]),
        )
    )


class TerrainSemanticsTest(unittest.TestCase):
    def test_height_is_invariant_to_terrain_elevation(self):
        for elevation in (-0.2, 0.0, 0.4):
            env = SimpleNamespace(
                scene={"base_terrain": ray_sensor(elevation + 0.25, elevation)}
            )
            self.assertAlmostEqual(float(terrain.base_height(env)), 0.25)
            self.assertLess(float(terrain.base_height_error(env, 0.25, 0.05)), 1e-10)

    def test_missing_ground_has_no_height_penalty_and_is_reported(self):
        env = SimpleNamespace(
            scene={"base_terrain": ray_sensor(0.25, float("nan"), True)}
        )
        self.assertEqual(float(terrain.base_height_error(env, 0.25, 0.05)), 0.0)
        self.assertEqual(float(terrain.ray_miss_fraction(env, ("base_terrain",))), 1.0)
        self.assertTrue(bool(terrain.terrain_lost(env)))
        self.assertTrue(torch.isfinite(terrain.terrain_scan(env, "base_terrain")).all())

    def test_foot_order_and_ground_relative_clearance(self):
        heights = [FOOT_RADIUS + value for value in (0.0, 0.01, 0.02, 0.03)]
        env = SimpleNamespace(
            scene={
                name: ray_sensor(0.4 + height, 0.4)
                for name, height in zip(FOOT_TERRAIN_SENSORS, heights)
            }
        )
        torch.testing.assert_close(
            terrain.foot_heights(env, FOOT_TERRAIN_SENSORS), torch.tensor([heights])
        )

    def test_clearance_respects_radius_command_and_missing_rays(self):
        command = torch.tensor([[0.3, 0.0, 0.0]])
        env = SimpleNamespace(
            scene={
                name: ray_sensor(0.4 + FOOT_RADIUS + 0.04, 0.4)
                for name in FOOT_TERRAIN_SENSORS
            },
            command_manager=SimpleNamespace(get_command=lambda _: command),
        )
        env.scene["robot"] = SimpleNamespace(
            data=SimpleNamespace(site_lin_vel_w=torch.ones(1, 4, 3))
        )
        asset = SimpleNamespace(name="robot", site_ids=slice(None))
        args = (env, FOOT_TERRAIN_SENSORS, asset, 0.04, "twist")
        self.assertLess(float(terrain.clearance_cost(*args)), 1e-6)
        for name in FOOT_TERRAIN_SENSORS:
            env.scene[name] = ray_sensor(0.4, float("nan"), True)
        self.assertEqual(float(terrain.clearance_cost(*args)), 0.0)
        command.zero_()
        self.assertEqual(float(terrain.clearance_cost(*args)), 0.0)

    def test_rough_tracking_does_not_penalize_vertical_motion(self):
        velocity = torch.tensor([[0.3, 0.0, 0.4]])
        env = SimpleNamespace(
            scene={
                "robot": SimpleNamespace(
                    data=SimpleNamespace(root_link_lin_vel_b=velocity)
                )
            },
            command_manager=SimpleNamespace(
                get_command=lambda _: torch.tensor([[0.3, 0.0, 0.0]])
            ),
        )
        self.assertEqual(
            float(track_linear_velocity(env, 0.5, "twist", z_weight=0.0)), 1.0
        )
        self.assertLess(float(track_linear_velocity(env, 0.5, "twist")), 0.5)


class RoughConfigTest(unittest.TestCase):
    def test_preserves_actor_and_control_without_changing_flat(self):
        flat, rough = (
            load_env_cfg(name) for name in ("CyberDog2-Flat", "CyberDog2-Rough")
        )
        self.assertEqual(flat.observations["actor"], rough.observations["actor"])
        self.assertEqual(flat.actions, rough.actions)
        self.assertEqual(
            flat.scene.entities["robot"].articulation,
            rough.scene.entities["robot"].articulation,
        )
        self.assertEqual((rough.sim.mujoco.timestep, rough.decimation), (0.001, 20))
        self.assertEqual(flat.scene.terrain.terrain_type, "plane")
        self.assertNotIn("z_weight", flat.rewards["track_linear_velocity"].params)
        self.assertEqual(rough.scene.sensors[1].primary.pattern[0], "trunk_collision")
        self.assertNotIn(".*_calf_collision", rough.scene.sensors[1].primary.pattern)
        self.assertNotIn("patch_boundary", rough.terminations)
        self.assertIs(rough.curriculum["terrain_levels"].func, terrain_levels)
        self.assertEqual(rough.scene.terrain.terrain_generator.num_rows, 10)
        self.assertEqual(
            rough.scene.terrain.terrain_generator.difficulty_range, (0.0, 1.0)
        )
        self.assertEqual(rough.scene.terrain.max_init_terrain_level, 0)

    def test_all_spawn_centers_have_valid_flat_support(self):
        cfg = load_env_cfg("CyberDog2-Rough").scene.terrain.terrain_generator
        spec = mujoco.MjSpec()
        generator = TerrainGenerator(cfg, device="cpu")
        generator.compile(spec)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertTrue((model.geom_group == 0).all())
        for name, origin in zip(
            TERRAIN_COLUMNS * cfg.num_rows, generator.terrain_origins.reshape(-1, 3)
        ):
            for dx, dy in (
                (0.0, 0.0),
                (0.3, 0.0),
                (-0.3, 0.0),
                (0.0, 0.3),
                (0.0, -0.3),
            ):
                p = origin + np.array([dx, dy, 1.0])
                geom = np.zeros(1, dtype=np.int32)
                distance = mujoco.mj_ray(
                    model,
                    data,
                    p,
                    np.array([0.0, 0.0, -1.0]),
                    np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
                    1,
                    -1,
                    geom,
                )
                self.assertGreaterEqual(distance, 0, name)
                self.assertAlmostEqual(p[2] - distance, origin[2], places=5, msg=name)

    def test_saved_generator_sensor_and_callbacks_roundtrip(self):
        cfg = load_env_cfg("CyberDog2-Rough")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dump_yaml(root / "params/env.yaml", asdict(cfg))
            dump_yaml(
                root / "params/agent.yaml", asdict(load_rl_cfg("CyberDog2-Rough"))
            )
            restored, _ = load_checkpoint_config(
                root / "model.pt", task="CyberDog2-Rough", randomized=True
            )
            self.assertEqual(asdict(cfg.scene.terrain), asdict(restored.scene.terrain))
            self.assertEqual(cfg.scene.sensors, restored.scene.sensors)
            self.assertEqual(cfg.rewards, restored.rewards)
            self.assertEqual(cfg.events, restored.events)
            self.assertEqual(cfg.curriculum, restored.curriculum)

    def test_fixed_difficulty_checkpoint_still_restores_its_original_config(self):
        cfg = load_env_cfg("CyberDog2-Rough")
        cfg.curriculum = {}
        generator = cfg.scene.terrain.terrain_generator
        generator.num_rows = 1
        generator.difficulty_range = (0.0, 0.0)
        generator.border_width = 0.0
        cfg.terminations["patch_boundary"] = TerminationTermCfg(
            func=terrain.patch_boundary, time_out=True
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dump_yaml(root / "params/env.yaml", asdict(cfg))
            dump_yaml(
                root / "params/agent.yaml", asdict(load_rl_cfg("CyberDog2-Rough"))
            )
            original = (root / "params/env.yaml").read_bytes()
            restored, _ = load_checkpoint_config(
                root / "model_500.pt", task="CyberDog2-Rough", randomized=True
            )
            self.assertEqual(restored.curriculum, {})
            self.assertEqual(restored.scene.terrain.terrain_generator.num_rows, 1)
            self.assertTrue(restored.terminations["patch_boundary"].time_out)
            self.assertEqual(original, (root / "params/env.yaml").read_bytes())


class Scene(dict):
    pass


class NativeCurriculumTest(unittest.TestCase):
    def setUp(self):
        generator = load_env_cfg("CyberDog2-Rough").scene.terrain.terrain_generator
        self.ground = SimpleNamespace(
            cfg=SimpleNamespace(terrain_generator=generator),
            terrain_levels=torch.tensor([0, 4, 4, 4, 9, 6]),
            terrain_types=torch.tensor([0, 3, 6, 7, 8, 9]),
            terrain_origins=torch.zeros(10, 10, 3),
            max_terrain_level=10,
        )
        self.ground.terrain_origins[:, :, 0] = torch.arange(10)[:, None] * 6.0
        self.ground.env_origins = self.ground.terrain_origins[
            self.ground.terrain_levels, self.ground.terrain_types
        ].clone()
        self.ground.update_env_origins = lambda ids, up, down: (
            TerrainEntity.update_env_origins(self.ground, ids, up, down)
        )
        position = self.ground.env_origins.clone()
        position[:, 0] += torch.tensor([3.1, 0.2, 2.1, 0.0, 3.1, 3.1])
        self.commands = torch.tensor(
            [
                [0.4, 0.0, 0.0],
                [0.4, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.0, 0.0, 0.4],
                [0.4, 0.0, 0.0],
                [0.4, 0.0, 0.0],
            ]
        )
        scene = Scene(
            robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=position))
        )
        scene.terrain = self.ground
        scene.env_origins = self.ground.env_origins
        self.env = SimpleNamespace(
            scene=scene,
            command_manager=SimpleNamespace(get_command=lambda _: self.commands),
            max_episode_length_s=20.0,
        )

    def test_native_upgrade_downgrade_hold_standing_and_subset(self):
        terrain_levels_vel(self.env, torch.arange(5), "twist")
        self.assertEqual(self.ground.terrain_levels[:4].tolist(), [1, 3, 4, 4])
        self.assertTrue(0 <= int(self.ground.terrain_levels[4]) < 10)
        self.assertEqual(int(self.ground.terrain_levels[5]), 6)
        torch.testing.assert_close(
            self.ground.env_origins,
            self.ground.terrain_origins[
                self.ground.terrain_levels, self.ground.terrain_types
            ],
        )

    def test_per_type_logging_never_advances_levels(self):
        before = self.ground.terrain_levels.clone()
        cfg = SimpleNamespace(params={"terrain_name": "noise"})
        logger = terrain_level_mean(cfg, self.env)
        self.assertEqual(float(logger(self.env, torch.arange(6), "noise")), 4.0)
        self.assertEqual(float(logger(self.env, torch.arange(6), "noise")), 4.0)
        torch.testing.assert_close(before, self.ground.terrain_levels)

    def test_lowest_level_cannot_underflow(self):
        self.env.scene["robot"].data.root_link_pos_w[0] = self.ground.env_origins[0]
        terrain_levels_vel(self.env, torch.tensor([0]), "twist")
        self.assertEqual(int(self.ground.terrain_levels[0]), 0)

    def test_initial_reset_never_advances_and_real_episode_uses_native_rule(self):
        self.env.num_envs = 6
        self.env.device = "cpu"
        self.env.episode_length_buf = torch.zeros(6, dtype=torch.long)
        initial = self.ground.terrain_levels.clone()
        terrain_levels(self.env, None, "twist")
        terrain_levels(self.env, slice(None), "twist")
        torch.testing.assert_close(initial, self.ground.terrain_levels)
        self.env.episode_length_buf = torch.tensor([0, 1, 1, 0, 0, 0])
        terrain_levels(self.env, torch.arange(6), "twist")
        self.assertEqual(self.ground.terrain_levels.tolist(), [0, 3, 4, 4, 9, 6])
        self.env.episode_length_buf[:] = 1
        terrain_levels(self.env, torch.tensor([0]), "twist")
        self.assertEqual(int(self.ground.terrain_levels[0]), 1)


if __name__ == "__main__":
    unittest.main()
