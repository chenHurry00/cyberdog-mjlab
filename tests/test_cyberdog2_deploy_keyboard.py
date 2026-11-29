"""验证键盘清零的模式语义，不连接 LCM、GPU 或电机。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

from cyberdog_deploy import config, tui


class DeployKeyboardTest(unittest.TestCase):
    def test_zero_command_preserves_mode_gains_and_reset_state(self):
        for mode in ("damping", "standing", "policy"):
            with self.subTest(mode=mode):
                ctrl = tui.ControlState(
                    vx=0.3, vy=-0.2, wz=0.4, mode=mode,
                    policy_kp=30.0, policy_kd=config.POLICY_KD,
                )
                screen = Mock()
                screen.getch.side_effect = [ord("0"), ord("z")]

                def check_draw(*args):
                    self.assertEqual((ctrl.vx, ctrl.vy, ctrl.wz), (0.0, 0.0, 0.0))
                    self.assertEqual(ctrl.mode, mode)
                    self.assertEqual(ctrl.mode_request, "")
                    self.assertEqual((ctrl.policy_kp, ctrl.policy_kd), (30.0, config.POLICY_KD))
                    self.assertFalse(ctrl.reset_requested)

                with patch.object(tui.curses, "wrapper", side_effect=lambda loop: loop(screen)), \
                     patch.object(tui.curses, "curs_set"), \
                     patch.object(tui.curses, "start_color"), \
                     patch.object(tui.curses, "use_default_colors"), \
                     patch.object(tui, "_draw", side_effect=check_draw) as draw, \
                     patch.object(tui.time, "sleep"):
                    tui.run_tui(ctrl, lambda: None, lambda: 0.0)
                self.assertEqual(draw.call_count, 2)
                self.assertTrue(ctrl.quit_requested)


if __name__ == "__main__":
    unittest.main()
