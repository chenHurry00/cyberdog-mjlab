"""验证分关节部署增益的发送顺序和键盘调节，不连接电机或GPU。"""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))

from cyberdog_deploy import config, tui  # noqa: E402


class DeployJointGainsTest(unittest.TestCase):
    def test_policy_sends_joint_gains_in_sdk_order(self):
        policy = ModuleType("cyberdog_deploy.policy")
        policy.Policy = Mock()
        with patch.dict(sys.modules, {"lcm": Mock(), "cyberdog_deploy.policy": policy}):
            spec = importlib.util.spec_from_file_location(
                "cyberdog_deploy.runner_gains_test",
                ROOT / "deploy/cyberdog_deploy/runner.py",
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        runner = module.DeployRunner.__new__(module.DeployRunner)
        runner.ctrl = tui.ControlState(policy_kd=tuple(np.arange(12) / 10 + 0.1))
        runner.bridge = Mock()
        runner.policy = Mock()
        runner.policy.infer.return_value = np.linspace(-0.1, 0.1, 12)
        runner.last_action = np.zeros(12, dtype=np.float32)
        runner.elapsed = 0.0
        state = module.RobotState()
        state.q[:] = config.SDK_DEFAULT_JOINT_POS
        runner._step_policy(state)
        q, kp, kd = runner.bridge.send.call_args[0]
        np.testing.assert_allclose(kp, 30.0)
        np.testing.assert_allclose(
            kd, np.asarray(runner.ctrl.policy_kd)[list(config.TRAIN_TO_SDK)]
        )
        expected = np.asarray(config.DEFAULT_JOINT_POS) + 0.25 * runner.last_action
        np.testing.assert_allclose(q, expected[list(config.TRAIN_TO_SDK)], atol=1e-7)

    def run_keys(self, keys):
        ctrl = tui.ControlState()
        screen = Mock()
        screen.getch.side_effect = list(map(ord, keys)) + [ord("z")]
        with patch.object(tui.curses, "wrapper", side_effect=lambda loop: loop(screen)), \
             patch.object(tui.curses, "curs_set"), \
             patch.object(tui.curses, "start_color"), \
             patch.object(tui.curses, "use_default_colors"), \
             patch.object(tui, "_draw"), \
             patch.object(tui.time, "sleep"):
            tui.run_tui(ctrl, lambda: None, lambda: 0.0)
        return ctrl

    def test_control_state_starts_from_deploy_kd(self):
        self.assertEqual(tui.ControlState().policy_kd, config.POLICY_KD)

    def test_period_adds_point_two_to_each_joint(self):
        expected = tuple(round(kd + 0.2, 2) for kd in config.POLICY_KD)
        self.assertEqual(self.run_keys(".").policy_kd, expected)

    def test_comma_subtracts_point_two_without_negative_damping(self):
        expected = tuple(max(0.0, round(kd - 0.2, 2)) for kd in config.POLICY_KD)
        self.assertEqual(self.run_keys(",").policy_kd, expected)
        self.assertEqual(self.run_keys("," * 30).policy_kd, (0.0,) * 12)

    def test_gain_changes_can_return_to_default_and_keep_zero_command(self):
        ctrl = self.run_keys(".,")
        self.assertEqual(ctrl.policy_kd, config.POLICY_KD)
        self.assertEqual((ctrl.vx, ctrl.vy, ctrl.wz), (0.0, 0.0, 0.0))
        self.assertEqual(ctrl.mode, "damping")

    def test_gain_display_keeps_per_joint_precision(self):
        screen = Mock()
        screen.getmaxyx.return_value = (30, 100)
        state = Mock()
        state.err_flag = 0
        state.motor_flags = np.zeros(12, dtype=np.int32)
        state.ctrl_interval = 0.02
        state.rpy = np.zeros(3)
        state.q = np.zeros(12)
        tui._draw(screen, tui.ControlState(), state, 0.5, 50)
        shown = "/".join(f"{kd:.2f}" for kd in config.POLICY_KD[:3])
        self.assertTrue(any(shown in str(call) for call in screen.addstr.call_args_list))


if __name__ == "__main__":
    unittest.main()
