"""部署常量必须与部署目标（Rough）的训练配置一致；任一侧改动而另一侧未同步时在这里失败。"""

# ruff: noqa: E402

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "deploy"))

import numpy as np

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_deploy import config
from cyberdog_mjlab.robot import JOINT_NAMES
from cyberdog_mjlab.tasks.rough_cfg import cyberdog2_rough_env_cfg


class DeployConfigParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = cyberdog2_rough_env_cfg()

    def test_policy_period(self):
        period = self.cfg.sim.mujoco.timestep * self.cfg.decimation
        self.assertAlmostEqual(period, config.POLICY_DT)

    def test_action_scale_and_default_offset(self):
        action = self.cfg.actions["joint_pos"]
        self.assertAlmostEqual(action.scale, config.ACTION_SCALE)
        self.assertTrue(action.use_default_offset)

    def test_default_joint_positions_follow_training_order(self):
        init = self.cfg.scene.entities["robot"].init_state.joint_pos
        expected = []
        for name in JOINT_NAMES:
            matches = [v for pattern, v in init.items() if re.fullmatch(pattern, name)]
            self.assertEqual(len(matches), 1, name)
            expected.append(matches[0])
        np.testing.assert_allclose(config.DEFAULT_JOINT_POS, expected, atol=1e-6)

    def test_actor_observation_layout_and_phase(self):
        terms = self.cfg.observations["actor"].terms
        self.assertEqual(
            tuple(terms),
            (
                "base_ang_vel",
                "projected_gravity",
                "command",
                "phase",
                "joint_pos",
                "joint_vel",
                "actions",
            ),
        )
        self.assertAlmostEqual(terms["phase"].params["period"], config.PHASE_PERIOD)
        self.assertEqual(config.OBS_DIM, 47)

    def test_policy_gains(self):
        motor = self.cfg.scene.entities["robot"].articulation.actuators[0].base_cfg
        self.assertAlmostEqual(motor.stiffness, config.POLICY_KP)
        np.testing.assert_allclose(config.POLICY_KD, [motor.damping] * len(JOINT_NAMES))


if __name__ == "__main__":
    unittest.main()
