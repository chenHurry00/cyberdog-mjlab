"""验证实机姿态消息到策略观测的坐标约定，不连接 LCM 或电机。"""

import math
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

# 测试使用真实消息编解码；仅替换网络依赖，禁止创建 LCM 连接。
with patch.dict(sys.modules, {"lcm": Mock()}):
    from cyberdog_deploy.bridge import LcmBridge, RobotState

from cyberdog_deploy import config
from cyberdog_deploy.lcm_types.state_estimator_lcmt import state_estimator_lcmt
from cyberdog_deploy.obs_builder import build_obs, projected_gravity


class DeployObservationTest(unittest.TestCase):
    def setUp(self):
        self.bridge = LcmBridge.__new__(LcmBridge)
        self.bridge._lock = threading.Lock()
        self.bridge._state = RobotState()
        self.bridge._state.q[:] = config.SDK_DEFAULT_JOINT_POS

    def receive_attitude(self, roll, pitch, yaw):
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        msg = state_estimator_lcmt()
        msg.quat = (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )
        msg.rpy = (roll, pitch, yaw)
        msg.omegaBody = (0.2, -0.3, 0.4)
        msg.aBody = (1.0, 2.0, 9.8)
        msg.p = (3.0, 4.0, 0.27)
        msg.vBody = (0.3, 0.1, -0.1)
        self.bridge._on_estimator("state_estimator", msg.encode())
        return self.bridge.snapshot(), msg

    def test_level_message_produces_downward_gravity_in_policy_observation(self):
        state, _ = self.receive_attitude(0.0, 0.0, 0.0)
        np.testing.assert_array_equal(state.quat, [0.0, 0.0, 0.0, 1.0])
        command = np.array([0.3, 0.0, 0.0])
        last_action = np.linspace(-0.5, 0.5, 12)
        obs = build_obs(state, command, last_action, 0.0)
        self.assertEqual(obs.shape, (47,))
        np.testing.assert_array_equal(obs[config.OBS_SLICES["projected_gravity"]], [0, 0, -1])
        np.testing.assert_allclose(obs[config.OBS_SLICES["command"]], command)
        np.testing.assert_allclose(obs[config.OBS_SLICES["last_action"]], last_action)
        np.testing.assert_allclose(obs[config.OBS_SLICES["joint_pos"]], 0, atol=1e-7)

    def test_gravity_is_independent_of_yaw(self):
        roll, pitch = 0.15, -0.25
        expected = [math.sin(pitch), -math.cos(pitch) * math.sin(roll),
                    -math.cos(pitch) * math.cos(roll)]
        for yaw in (-math.pi, -1.83, 0.0, math.pi / 2, math.pi):
            with self.subTest(yaw=yaw):
                state, _ = self.receive_attitude(roll, pitch, yaw)
                np.testing.assert_allclose(projected_gravity(state.quat), expected, atol=2e-7)

    def test_random_attitudes_match_gravity_from_roll_pitch(self):
        for roll, pitch, yaw in np.random.RandomState(42).uniform(-math.pi, math.pi, (1000, 3)):
            state, _ = self.receive_attitude(roll, pitch, yaw)
            expected = [math.sin(pitch), -math.cos(pitch) * math.sin(roll),
                        -math.cos(pitch) * math.cos(roll)]
            np.testing.assert_allclose(projected_gravity(state.quat), expected, atol=2e-7)

    def test_other_estimator_fields_and_snapshot_are_preserved(self):
        state, msg = self.receive_attitude(0.1, -0.2, 0.3)
        for actual, expected in ((state.rpy, msg.rpy), (state.omega, msg.omegaBody),
                                 (state.acc, msg.aBody), (state.pos, msg.p),
                                 (state.v_body, msg.vBody)):
            np.testing.assert_allclose(actual, expected, atol=5e-7)
        state.quat[:] = 0
        self.assertAlmostEqual(np.linalg.norm(self.bridge.snapshot().quat), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
