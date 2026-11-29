"""验证 GPU 资源归属、异常退出和控制线程收尾；不连接 GPU 或电机。"""

import importlib.util
import sys
import threading
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PolicyCleanupTest(unittest.TestCase):
    def setUp(self):
        self.cuda = Mock()
        pycuda = ModuleType("pycuda")
        pycuda.driver = self.cuda
        with patch.dict(
            sys.modules,
            {"pycuda": pycuda, "pycuda.driver": self.cuda, "tensorrt": Mock()},
        ):
            self.module = load_module(
                "policy_cleanup_test", ROOT / "deploy/cyberdog_deploy/policy.py"
            )
        self.events = []
        self.cuda_context = self.cuda.Device.return_value.make_context.return_value
        self.cuda_context.pop.side_effect = lambda: self.events.append("pop")
        self.cuda_context.detach.side_effect = lambda: self.events.append("detach")

    def make_policy(self):
        def load(policy, path):
            policy.stream = Mock()
            policy.stream.synchronize.side_effect = lambda: self.events.append("sync")
            for name in ("_dev_in", "_dev_out"):
                allocation = Mock()
                allocation.free.side_effect = lambda n=name: self.events.append(n)
                setattr(policy, name, allocation)

        with patch.object(self.module.Policy, "_load", load):
            return self.module.Policy("unused.engine")

    def test_close_releases_buffers_before_popping_and_is_idempotent(self):
        policy = self.make_policy()
        policy.close()
        policy.close()
        self.assertEqual(self.events, ["sync", "_dev_in", "_dev_out", "pop", "detach"])

    def test_initialization_failure_pops_context(self):
        with patch.object(
            self.module.Policy, "_load", side_effect=OSError("bad engine")
        ):
            with self.assertRaisesRegex(OSError, "bad engine"):
                self.module.Policy("bad.engine")
        self.assertEqual(self.events, ["pop", "detach"])

    def test_stream_failure_still_frees_and_pops_context(self):
        policy = self.make_policy()
        policy.stream.synchronize.side_effect = RuntimeError("GPU failure")
        with self.assertRaisesRegex(RuntimeError, "GPU failure"):
            policy.close()
        self.assertEqual(self.events, ["_dev_in", "_dev_out", "pop", "detach"])

    def test_buffer_release_failure_still_pops_and_detaches_context(self):
        policy = self.make_policy()
        policy._dev_in.free.side_effect = RuntimeError("free failed")
        with self.assertRaisesRegex(RuntimeError, "free failed"):
            policy.close()
        self.assertEqual(self.events, ["sync", "pop", "detach"])


class DeployControlThreadTest(unittest.TestCase):
    def run_main(self, failure=None):
        events = []
        stepped = threading.Event()
        parent_thread = threading.get_ident()

        class Runner:
            def __init__(self, engine, ctrl, dry_run=False):
                self.ctrl = ctrl
                events.append(("init", threading.get_ident()))

            def start(self):
                if failure == "start":
                    raise RuntimeError("startup failed")

            def step(self):
                stepped.set()
                if failure == "step":
                    raise RuntimeError("inference failed")

            def shutdown(self):
                events.append(("close", threading.get_ident()))

            def state_snapshot(self):
                return None

            def latency(self):
                return 0.0

        dependency = ModuleType("cyberdog_deploy.runner")
        dependency.DeployRunner = Runner
        with patch.dict(sys.modules, {"cyberdog_deploy.runner": dependency}):
            module = load_module(
                "run_deploy_lifecycle_test", ROOT / "scripts/run_deploy.py"
            )

        def tui(ctrl, get_state, get_latency):
            self.assertTrue(stepped.wait(1))
            if failure == "tui":
                raise RuntimeError("terminal failed")
            ctrl.quit_requested = True

        with (
            patch.object(module, "run_tui", tui),
            patch.object(
                sys, "argv", ["run_deploy.py", "--engine", "unused", "--dry-run"]
            ),
        ):
            if failure:
                with self.assertRaises(RuntimeError) as caught:
                    module.main()
                if failure in ("start", "step"):
                    self.assertIn("failed", str(caught.exception.__cause__))
            else:
                module.main()
        self.assertEqual([e[0] for e in events], ["init", "close"])
        self.assertEqual(events[0][1], events[1][1])
        self.assertNotEqual(events[0][1], parent_thread)

    def test_normal_exit_closes_in_owner_thread(self):
        self.run_main()

    def test_startup_failure_unblocks_main_and_cleans_up(self):
        self.run_main("start")

    def test_inference_failure_cleans_up(self):
        self.run_main("step")

    def test_terminal_failure_joins_and_cleans_up(self):
        self.run_main("tui")


class RunnerShutdownTest(unittest.TestCase):
    def test_failed_damping_still_stops_bridge_and_closes_policy(self):
        policy = ModuleType("cyberdog_deploy.policy")
        policy.Policy = Mock()
        with patch.dict(sys.modules, {"lcm": Mock(), "cyberdog_deploy.policy": policy}):
            module = load_module(
                "cyberdog_deploy.runner_cleanup_test",
                ROOT / "deploy/cyberdog_deploy/runner.py",
            )
        runner = module.DeployRunner.__new__(module.DeployRunner)
        runner.bridge = Mock()
        runner.policy = Mock()
        runner.bridge.send_damping.side_effect = RuntimeError("send failed")
        with self.assertRaisesRegex(RuntimeError, "send failed"):
            runner.shutdown()
        runner.bridge.stop.assert_called_once_with()
        runner.policy.close.assert_called_once_with()


class MotorActivationTest(unittest.TestCase):
    def activate(self, clear_after):
        policy = ModuleType("cyberdog_deploy.policy")
        policy.Policy = Mock()
        with patch.dict(sys.modules, {"lcm": Mock(), "cyberdog_deploy.policy": policy}):
            module = load_module(
                "cyberdog_deploy.runner_activation_test",
                ROOT / "deploy/cyberdog_deploy/runner.py",
            )
        runner = module.DeployRunner.__new__(module.DeployRunner)
        runner.bridge = Mock()
        now = [0.0]
        runner.bridge.snapshot.side_effect = lambda: Mock(
            err_flag=0 if now[0] >= clear_after else 2
        )

        def sleep(dt):
            now[0] += dt

        with (
            patch.object(module.time, "monotonic", side_effect=lambda: now[0]),
            patch.object(module.time, "sleep", side_effect=sleep),
        ):
            if clear_after > 6:
                with self.assertRaisesRegex(RuntimeError, "激活超时"):
                    runner._activate_motor_mode()
            else:
                runner._activate_motor_mode()
        runner.bridge.send_damping.assert_not_called()
        return runner.bridge.send_zero.call_count, now[0]

    def test_cold_start_waits_for_firmware_acknowledgment(self):
        count, elapsed = self.activate(2.5)
        self.assertGreaterEqual(count, 250)
        self.assertGreaterEqual(elapsed, 2.5)

    def test_ready_board_still_receives_minimum_activation_frames(self):
        count, _ = self.activate(0)
        self.assertEqual(count, 100)

    def test_missing_acknowledgment_fails_with_zero_gain_commands_only(self):
        _, elapsed = self.activate(float("inf"))
        self.assertGreaterEqual(elapsed, 6)


if __name__ == "__main__":
    unittest.main()
