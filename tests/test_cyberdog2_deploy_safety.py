"""验证策略输出异常时不下发电机指令；不连接 LCM、GPU 或电机。"""

import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

# 仅替换网络与 GPU 依赖，运行器与观测构建使用真实实现。
pycuda = ModuleType("pycuda")
pycuda.driver = Mock()
with patch.dict(
    sys.modules,
    {"lcm": Mock(), "pycuda": pycuda, "pycuda.driver": pycuda.driver, "tensorrt": Mock()},
):
    from cyberdog_deploy.bridge import RobotState
    from cyberdog_deploy.runner import DeployRunner, Mode
    from cyberdog_deploy.tui import ControlState


class PolicyOutputGuardTest(unittest.TestCase):
    def make_runner(self, action):
        runner = DeployRunner.__new__(DeployRunner)
        runner.ctrl = ControlState()
        runner.policy = Mock()
        runner.policy.infer.return_value = action
        runner.bridge = Mock()
        runner.last_action = np.zeros(12, dtype=np.float32)
        runner.elapsed = 0.0
        runner.latency_ms = 0.0
        runner.mode = Mode.POLICY
        runner.stand_progress = 1.0
        return runner

    def test_non_finite_action_falls_back_to_damping_without_sending_targets(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad=bad):
                action = np.zeros(12, dtype=np.float32)
                action[3] = bad
                runner = self.make_runner(action)
                runner._step_policy(RobotState())
                self.assertEqual(runner.mode, Mode.DAMPING)
                self.assertEqual(runner.stand_progress, 0.0)
                runner.bridge.send_damping.assert_called_once_with()
                runner.bridge.send.assert_not_called()
                self.assertTrue(np.isfinite(runner.last_action).all())

    def test_finite_action_is_sent_and_mode_unchanged(self):
        runner = self.make_runner(np.zeros(12, dtype=np.float32))
        runner._step_policy(RobotState())
        self.assertEqual(runner.mode, Mode.POLICY)
        runner.bridge.send_damping.assert_not_called()
        runner.bridge.send.assert_called_once()
        q_des = runner.bridge.send.call_args.args[0]
        self.assertTrue(np.isfinite(q_des).all())


if __name__ == "__main__":
    unittest.main()
