#!/usr/bin/env python3
"""小规模真实 MJLab 检查：随机化采样、有限性、力矩保护与 reset。"""

# ruff: noqa: E402

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MUJOCO_GL", "disable")

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.tasks.mdp.metrics import motor_diagnostic
from cyberdog_mjlab.tasks.runner import actuator_metadata


def check(
    device: str = "cuda:0", num_envs: int = 16, steps: int = 250, seed: int = 714
):
    cfg = load_env_cfg("CyberDog2-Flat")
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.sim.nan_guard.enabled = True
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        obs, _ = env.reset(seed=seed)
        robot = env.scene["robot"]
        actuator = robot.actuators[0]
        motor = actuator.base_actuator
        assert obs["actor"].shape == (num_envs, 47)
        assert obs["critic"].shape == (num_envs, 74)
        assert env.action_manager.total_action_dim == 12

        def bounded(tensor, low, high):
            assert torch.isfinite(tensor).all()
            assert (tensor >= low - 1e-5).all() and (tensor <= high + 1e-5).all()

        def check_motor_samples():
            bounded(motor.stiffness, 27, 33)
            bounded(motor.damping, 0.45, 0.55)
            bounded(motor.motor_strength, 0.8, 1.2)
            bounded(robot.data.encoder_bias, -0.035, 0.035)

        check_motor_samples()
        mj_model = env.sim.mj_model
        trunk_id = mj_model.body("robot/trunk").id
        masses = env.sim.model.body_mass
        bounded(masses[:, trunk_id], 3.53, 4.53)
        links = [
            i
            for i in range(mj_model.nbody)
            if mj_model.body(i).name.startswith("robot/") and i != trunk_id
        ]
        defaults = env.sim.get_default_field("body_mass")
        mass_scale = masses[:, links] / defaults[links]
        bounded(mass_scale, 0.9, 1.1)
        inertia = env.sim.model.body_inertia[:, links]
        default_inertia = env.sim.get_default_field("body_inertia")[links]
        torch.testing.assert_close(
            inertia.sort(dim=-1).values,
            default_inertia.sort(dim=-1).values[None] * mass_scale[:, :, None],
            atol=1e-6,
            rtol=1e-4,
        )
        com = env.sim.model.body_ipos[:, trunk_id]
        default_com = env.sim.get_default_field("body_ipos")[trunk_id]
        bounded(com - default_com, -0.01, 0.01)
        collision_ids = [
            i
            for i in range(mj_model.ngeom)
            if mj_model.geom(i).name.startswith("robot/")
            and mj_model.geom(i).name.endswith("_collision")
        ]
        friction = env.sim.model.geom_friction[:, collision_ids, 0]
        bounded(friction, 0.5, 1.5)
        torch.testing.assert_close(friction, friction[:, :1].expand_as(friction))
        assert (mj_model.geom_condim[collision_ids] == 3).all()
        assert (mj_model.geom_priority[collision_ids] == 1).all()
        assert (mj_model.geom_conaffinity[collision_ids] == 1).all()
        assert (mj_model.geom_solref[collision_ids, 0] == 0.02).all()
        assert (mj_model.geom_solimp[collision_ids, 2] == 0.001).all()
        assert torch.all(inertia > 0)
        assert torch.all(env.sim.model.body_inertia[:, trunk_id] > 0)
        samples = {
            "kp_range": [float(motor.stiffness.min()), float(motor.stiffness.max())],
            "kd_range": [float(motor.damping.min()), float(motor.damping.max())],
            "strength_range": [
                float(motor.motor_strength.min()),
                float(motor.motor_strength.max()),
            ],
            "trunk_mass_range_kg": [
                float(masses[:, trunk_id].min()),
                float(masses[:, trunk_id].max()),
            ],
            "link_mass_scale_range": [float(mass_scale.min()), float(mass_scale.max())],
            "com_offset_max_m": float((com - default_com).abs().max()),
            "effective_friction_range": [float(friction.min()), float(friction.max())],
            "robot_collision_geoms": len(collision_ids),
            "contact_baseline": "pyramidal/1; condim3; self-collision; default solref/solimp",
        }
        seen_lags = set()
        failures = 0
        max_torque = 0.0
        metric_names = (
            "position_error_rad",
            "error_clip_fraction",
            "torque_saturation_fraction",
            "strength",
            "delay_ms",
        )
        metric_sum = torch.zeros(len(metric_names), device=device)
        action = torch.zeros(num_envs, 12, device=device)
        with torch.inference_mode():
            for step in range(steps):
                # 小幅正弦残差用于覆盖非零动作链路，不用于评价策略步态。
                action.fill_(0.1 * math.sin(step * 0.1))
                obs, reward, terminated, truncated, _ = env.step(action)
                failures += int(terminated.sum())
                assert all(
                    torch.isfinite(t).all()
                    for t in (
                        *obs.values(),
                        reward,
                        robot.data.joint_pos,
                        robot.data.joint_vel,
                    )
                )
                bounded(robot.data.actuator_force, -12, 12)
                check_motor_samples()
                max_torque = max(
                    max_torque, float(robot.data.actuator_force.abs().max())
                )
                seen_lags.update(actuator.current_lags.tolist())
                for index, name in enumerate(metric_names):
                    metric_sum[index] += motor_diagnostic(env, name).mean()
                if step == steps // 2:
                    # 实际事件管理器 reset 单行，未 reset 的增益/强度保持不变。
                    strengths = motor.motor_strength[1:].clone()
                    gains = motor.stiffness[1:].clone()
                    env._reset_idx(torch.tensor([0], device=device))
                    assert actuator.history_steps[0] == 0
                    torch.testing.assert_close(motor.motor_strength[1:], strengths)
                    torch.testing.assert_close(motor.stiffness[1:], gains)
        assert seen_lags == {0, 5, 10, 15, 20}, seen_lags
        print(
            json.dumps(
                {
                    "seed": seed,
                    "num_envs": num_envs,
                    "steps": steps,
                    "actor_dim": 47,
                    "critic_dim": 74,
                    "action_dim": 12,
                    "actuator": actuator_metadata(cfg),
                    "samples": samples,
                    "lags_seen": sorted(seen_lags),
                    "max_abs_torque_nm": max_torque,
                    "reset_isolation_passed": True,
                    "scripted_motion_terminations": failures,
                    "metrics_last_substep_mean": dict(
                        zip(metric_names, (metric_sum / steps).tolist())
                    ),
                    "scope": "interface and distribution smoke; no trained-policy robustness claim",
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    tyro.cli(check)
