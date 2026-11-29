"""固件执行器、动作延迟、reset 隔离和检查点兼容回归。"""

# ruff: noqa: E402

import math
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.envs.mdp.observations import joint_pos_rel
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.actuators.cyberdog_motor import (
    CyberDogDelayedActuatorCfg,
    CyberDogMotorActuatorCfg,
)
from cyberdog_mjlab.robot import JOINT_NAMES
from cyberdog_mjlab.tasks.checkpoint_config import load_checkpoint_config
from cyberdog_mjlab.tasks.env_cfg import cyberdog2_base_env_cfg
from cyberdog_mjlab.tasks.mdp.domain_randomization import (
    motor_strength,
    push_by_episode_step,
    reset_joints_scaled,
)
from cyberdog_mjlab.tasks.mdp.metrics import motor_diagnostic
from cyberdog_mjlab.tasks.mdp.rewards import joint_acc_control_l2
from cyberdog_mjlab.tasks.runner import actuator_metadata


def make_actuator(lag, lag_step=1, max_lag=None, update_period=4):
    data = SimpleNamespace(
        default_joint_pos=torch.zeros(2, 12), encoder_bias=torch.full((2, 12), 0.02)
    )
    entity = SimpleNamespace(
        data=data, indexing=SimpleNamespace(ctrl_ids=torch.arange(12))
    )
    cfg = CyberDogDelayedActuatorCfg(
        base_cfg=CyberDogMotorActuatorCfg(
            target_names_expr=JOINT_NAMES,
            stiffness=30,
            damping=0.5,
            effort_limit=12,
        ),
        delay_min_lag=lag,
        delay_max_lag=lag if max_lag is None else max_lag,
        delay_update_period=update_period,
        delay_lag_step=lag_step,
        delay_per_env_phase=False,
    )
    actuator = cfg.build(entity, list(range(12)), list(JOINT_NAMES))
    actuator.base_actuator._mjs_actuators = [SimpleNamespace(id=i) for i in range(12)]
    actuator.initialize(None, None, SimpleNamespace(nworld=2), "cpu")
    return actuator


def command(target, vel=0.0, effort=0.0):
    return ActuatorCmd(
        position_target=torch.full((2, 12), float(target)),
        velocity_target=torch.zeros(2, 12),
        effort_target=torch.full((2, 12), effort),
        pos=torch.zeros(2, 12),
        vel=torch.full((2, 12), vel),
    )


class MotorTest(unittest.TestCase):
    def test_error_protection_precedes_pd_and_final_torque_limit(self):
        motor = make_actuator(0).base_actuator
        actual = motor.compute(command(1.0))
        expected = torch.tensor([8, 10, 12] * 4) * math.pi / 180 * 30
        torch.testing.assert_close(actual, expected.expand(2, -1))
        self.assertTrue(motor.error_clipped.all())
        motor.motor_strength.fill_(1.2)
        saturated = motor.compute(command(1.0, vel=-100, effort=5.0))
        torch.testing.assert_close(saturated, torch.full((2, 12), 12.0))
        self.assertTrue(motor.torque_saturated.all())
        reverse = motor.compute(command(-1.0, vel=100, effort=-5.0))
        torch.testing.assert_close(reverse, -saturated)

    def test_substep_delay_all_lags_including_first_policy_period(self):
        # 8 子步用于覆盖训练范围外的 40 ms 历史索引。
        for lag in (0, 1, 2, 3, 4, 8):
            actuator = make_actuator(lag)
            for step in range(12):
                current = 0.1 * (step // 4 + 1)
                actuator.compute(command(current))
                old_step = step - lag
                expected = -0.02 if old_step < 0 else 0.1 * (old_step // 4 + 1)
                torch.testing.assert_close(
                    actuator.base_actuator.applied_position_target,
                    torch.full((2, 12), expected),
                )

    def test_partial_reset_clears_only_selected_environment_history(self):
        actuator = make_actuator(4)
        for _ in range(8):
            actuator.compute(command(0.3))
        actuator.reset(torch.tensor([0]))
        actuator.entity.data.encoder_bias[0] = 0.035
        for _ in range(4):
            actuator.compute(command(0.7))
            target = actuator.base_actuator.applied_position_target
            torch.testing.assert_close(target[0], torch.full((12,), -0.035))
            torch.testing.assert_close(target[1], torch.full((12,), 0.3))
        actuator.compute(command(0.9))
        torch.testing.assert_close(
            actuator.base_actuator.applied_position_target, torch.full((2, 12), 0.7)
        )

    def test_fine_physics_preserves_five_millisecond_delay_bins(self):
        for lag in (0, 5, 10, 15, 20, 40):
            actuator = make_actuator(lag, lag_step=5, update_period=20)
            for step in range(60):
                actuator.compute(command(0.1 * (step // 20 + 1)))
                old_step = step - lag
                expected = -0.02 if old_step < 0 else 0.1 * (old_step // 20 + 1)
                torch.testing.assert_close(
                    actuator.base_actuator.applied_position_target,
                    torch.full((2, 12), expected),
                )
        actuator = make_actuator(0, lag_step=5, max_lag=20, update_period=20)
        seen = set()
        for _ in range(40):
            actuator.compute(command(0.1))
            lag = actuator.current_lags.clone()
            seen.update(lag.tolist())
            for _ in range(19):
                actuator.compute(command(0.1))
                torch.testing.assert_close(actuator.current_lags, lag)
        self.assertEqual(seen, {0, 5, 10, 15, 20})

    def test_lag_is_shared_by_joints_and_held_for_a_policy_period(self):
        actuator = make_actuator(0)
        # 使用与训练相同的 0..4 范围，而非固定 lag。
        from mjlab.utils.buffers import DelayBuffer

        actuator._delay_buffers["position"] = DelayBuffer(
            0,
            4,
            2,
            "cpu",
            update_period=4,
            per_env_phase=False,
        )
        actuator.cfg.delay_max_lag = 4
        seen = set()
        for _ in range(40):
            actuator.compute(command(0.2))
            lag = actuator.current_lags.clone()
            seen.update(lag.tolist())
            for _ in range(3):
                actuator.compute(command(0.2))
                torch.testing.assert_close(actuator.current_lags, lag)
        self.assertEqual(seen, set(range(5)))

    def test_strength_reset_does_not_accumulate_or_modify_other_rows(self):
        actuator = make_actuator(0)
        env = SimpleNamespace(scene={"robot": SimpleNamespace(actuators=[actuator])})
        for _ in range(10):
            motor_strength(env, torch.tensor([0]), (0.8, 0.8))
        torch.testing.assert_close(
            actuator.base_actuator.motor_strength[0], torch.full((12,), 0.8)
        )
        torch.testing.assert_close(
            actuator.base_actuator.motor_strength[1], torch.ones(12)
        )

    def test_diagnostics_return_per_environment_values_in_physical_units(self):
        actuator = make_actuator(2)
        for _ in range(3):
            actuator.compute(command(0.2))
        env = SimpleNamespace(
            scene={"robot": SimpleNamespace(actuators=[actuator])},
            cfg=SimpleNamespace(
                sim=SimpleNamespace(mujoco=SimpleNamespace(timestep=0.005))
            ),
        )
        for name, expected in (
            ("position_error_rad", 0.2),
            ("error_clip_fraction", 2 / 3),
            ("torque_saturation_fraction", 0.0),
            ("strength", 1.0),
            ("delay_ms", 10.0),
        ):
            torch.testing.assert_close(
                motor_diagnostic(env, name), torch.full((2,), expected)
            )


class Sim2realConfigTest(unittest.TestCase):
    def test_control_acceleration_uses_policy_dt_and_resets_only_selected_rows(self):
        velocity = torch.zeros(2, 12)
        robot = SimpleNamespace(data=SimpleNamespace(joint_vel=velocity))
        env = SimpleNamespace(scene={"robot": robot}, step_dt=0.02)
        term = joint_acc_control_l2(None, env)
        velocity.fill_(0.2)
        torch.testing.assert_close(
            term(env), torch.full((2,), 1200.0), atol=0.02, rtol=0
        )
        torch.testing.assert_close(term(env), torch.zeros(2))
        # reset 的跳变不能跨回合扣分，也不能清掉仍在运行的环境历史。
        velocity[0] = -20
        velocity[1] = 0.4
        term.reset(torch.tensor([0]))
        torch.testing.assert_close(term(env), torch.tensor([0.0, 1200.0]))
        env.step_dt = 0.01
        velocity += 0.1
        torch.testing.assert_close(
            term(env), torch.full((2,), 1200.0), atol=0.02, rtol=0
        )

    def test_episode_push_replaces_velocity_and_preserves_z(self):
        velocity = torch.full((3, 6), 2.0)
        robot = SimpleNamespace(data=SimpleNamespace(root_link_vel_w=velocity))
        writes = []
        robot.write_root_link_velocity_to_sim = lambda v, env_ids: writes.append(
            (v, env_ids)
        )
        env = SimpleNamespace(
            scene={"robot": robot}, episode_length_buf=torch.tensor([0, 200, 201])
        )
        push_by_episode_step(env, None, max_vel_xy=0.0, max_ang_vel=0.0)
        actual, ids = writes.pop()
        torch.testing.assert_close(ids, torch.tensor([0, 2]))
        torch.testing.assert_close(actual[:, :2], torch.zeros(2, 2))
        torch.testing.assert_close(actual[:, 2], torch.full((2,), 2.0))
        torch.testing.assert_close(actual[:, 3:], torch.zeros(2, 3))
        push_by_episode_step(env, torch.tensor([1]))
        self.assertFalse(writes)

    def test_scaled_reset_uses_default_pose_without_touching_other_rows(self):
        default = torch.tensor([[0.1, 0.8, -1.4], [-0.1, 0.8, -1.4]])
        robot = SimpleNamespace(data=SimpleNamespace(default_joint_pos=default))
        writes = []
        robot.write_joint_state_to_sim = lambda q, v, env_ids: writes.append(
            (q, v, env_ids)
        )
        env = SimpleNamespace(scene={"robot": robot})
        for _ in range(2):
            reset_joints_scaled(env, torch.tensor([1]), scale_range=(1.5, 1.5))
            q, v, ids = writes.pop()
            torch.testing.assert_close(q, default[1:] * 1.5)
            torch.testing.assert_close(v, torch.zeros_like(q))
            torch.testing.assert_close(ids, torch.tensor([1]))

    def test_flat_only_and_nominal_play(self):
        cfg, play = (
            load_env_cfg("CyberDog2-Flat"),
            load_env_cfg("CyberDog2-Flat", play=True),
        )
        motor = cfg.scene.entities["robot"].articulation.actuators[0]
        self.assertIsInstance(motor, CyberDogDelayedActuatorCfg)
        self.assertEqual(motor.base_cfg.stiffness, 30)
        self.assertEqual(motor.delay_update_period, cfg.decimation)
        self.assertEqual(cfg.sim.mujoco.cone, "pyramidal")
        self.assertEqual(cfg.sim.mujoco.impratio, 1.0)
        self.assertEqual(
            play.scene.entities["robot"].articulation.actuators[0].delay_max_lag, 0
        )
        self.assertEqual(set(play.events), {"reset_base", "reset_robot_joints"})
        for task in ("CyberDog2-AMP-Flat", "CyberDog2-AMP-Flat-25cm"):
            amp = load_env_cfg(task)
            self.assertIsInstance(
                amp.scene.entities["robot"].articulation.actuators[0],
                BuiltinPositionActuatorCfg,
            )
            self.assertNotIn("motor_strength", amp.events)

    def test_encoder_offset_is_not_silently_added_to_observations(self):
        cfg = load_env_cfg("CyberDog2-Flat")
        actor = cfg.observations["actor"].terms["joint_pos"]
        critic = cfg.observations["critic"].terms["joint_pos"]
        data = SimpleNamespace(
            default_joint_pos=torch.zeros(2, 12),
            joint_pos=torch.ones(2, 12),
            joint_pos_biased=torch.full((2, 12), 1.03),
        )
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
        for term in (actor, critic):
            self.assertIs(term.func, joint_pos_rel)
            torch.testing.assert_close(term.func(env, **term.params), torch.ones(2, 12))
        torch.testing.assert_close(
            joint_pos_rel(env, biased=True), data.joint_pos_biased
        )

    def test_new_and_legacy_yaml_preserve_execution_model(self):
        for cfg in (load_env_cfg("CyberDog2-Flat"), cyberdog2_base_env_cfg()):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                dump_yaml(root / "params" / "env.yaml", asdict(cfg))
                dump_yaml(
                    root / "params" / "agent.yaml",
                    asdict(load_rl_cfg("CyberDog2-Flat")),
                )
                randomized, _ = load_checkpoint_config(
                    root / "model.pt", randomized=True
                )
                nominal, _ = load_checkpoint_config(root / "model.pt")
            self.assertEqual(
                randomized.scene.entities["robot"].articulation.actuators,
                cfg.scene.entities["robot"].articulation.actuators,
            )
            self.assertEqual(randomized.events, cfg.events)
            self.assertEqual(randomized.observations, cfg.observations)
            actuator = nominal.scene.entities["robot"].articulation.actuators[0]
            if isinstance(actuator, CyberDogDelayedActuatorCfg):
                self.assertEqual(actuator.delay_max_lag, 0)
                self.assertEqual(actuator.base_cfg.stiffness, 30)
                self.assertNotIn("pd_gains", nominal.events)
                self.assertNotIn("encoder_bias", nominal.events)
            else:
                self.assertEqual(actuator.stiffness, 20)

    def test_export_metadata_has_model_units_and_nominal_gains(self):
        metadata = actuator_metadata(load_env_cfg("CyberDog2-Flat"))
        self.assertEqual(metadata["action_delay_unit"], "physics_step")
        self.assertEqual(metadata["action_delay_range_steps"], "(0, 20)")
        self.assertEqual(metadata["action_delay_quantum_steps"], "5")
        self.assertEqual(metadata["nominal_kp"], "30.0")
        self.assertEqual(metadata["joint_stiffness"], [30.0] * 12)
        self.assertEqual(metadata["joint_damping"], [0.5] * 12)
        self.assertEqual(
            actuator_metadata(cyberdog2_base_env_cfg())["actuator_model"],
            "legacy_builtin_position",
        )

    def test_unknown_execution_version_is_rejected(self):
        cfg = load_env_cfg("CyberDog2-Flat")
        cfg.scene.entities["robot"].articulation.actuators[
            0
        ].base_cfg.model_version = "unknown_v2"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dump_yaml(root / "params" / "env.yaml", asdict(cfg))
            dump_yaml(
                root / "params" / "agent.yaml", asdict(load_rl_cfg("CyberDog2-Flat"))
            )
            with self.assertRaisesRegex(ValueError, "未知执行器版本"):
                load_checkpoint_config(root / "model.pt")


if __name__ == "__main__":
    unittest.main()
