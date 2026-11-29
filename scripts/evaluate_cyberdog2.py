#!/usr/bin/env python3
"""用固定速度场景评估行走；回报不作为独立验收指标。"""

# ruff: noqa: E402

import hashlib
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
os.environ.setdefault("MUJOCO_GL", "disable")

import numpy as np
import onnxruntime as ort
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_runner_cls

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.actuators.cyberdog_motor import CyberDogDelayedActuator
from cyberdog_mjlab.tasks.checkpoint_config import load_checkpoint_config
from cyberdog_mjlab.tasks.mdp.metrics import motor_diagnostic
from cyberdog_mjlab.tasks.runner import actuator_metadata

SCENARIOS = {
    "stand": (0.0, 0.0, 0.0),
    "forward_0.3": (0.3, 0.0, 0.0),
    "forward_0.6": (0.6, 0.0, 0.0),
    "backward": (-0.3, 0.0, 0.0),
    "left": (0.0, 0.2, 0.0),
    "right": (0.0, -0.2, 0.0),
    "turn_left": (0.0, 0.0, 0.5),
    "turn_right": (0.0, 0.0, -0.5),
}


def evaluate(
    checkpoint_file: Path,
    output: Path | None = None,
    device: str = "cuda:0",
    num_envs: int = 32,
    duration: float = 20.0,
    seed: int = 2026,
    policy_command_gain: float = 1.0,
    params_dir: Path | None = None,
    task: str = "CyberDog2-Flat",
    randomized: bool = False,
) -> None:
    cfg, agent = load_checkpoint_config(checkpoint_file, params_dir, task, randomized)
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = duration + 1.0
    cfg.sim.nan_guard.enabled = True
    height_term = cfg.rewards.get("base_height")
    height_target = (
        height_term.params["target_height"] if height_term is not None else None
    )
    cmd_cfg = cfg.commands["twist"]
    cmd_cfg.resampling_time_range = (1e9, 1e9)
    cmd_cfg.rel_standing_envs = 0.0
    env_cls = getattr(cfg, "class_type", ManagerBasedRlEnv)
    env = env_cls(cfg=cfg, device=device)
    results = {}
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner_cls = load_runner_cls(task)
        runner = runner_cls(wrapped, asdict(agent), device=device)
        runner.load(str(checkpoint_file), load_cfg={"actor": True}, map_location=device)
        policy = runner.get_inference_policy(device=device)
        export_dir = checkpoint_file.parent / "exports" / checkpoint_file.stem
        runner.export_policy_to_onnx(str(export_dir))
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(export_dir / "policy.onnx"),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        example = wrapped.get_observations()
        with torch.inference_mode():
            expected = policy(example).cpu().numpy()
        actual = session.run(
            None, {session.get_inputs()[0].name: example["actor"][:1].cpu().numpy()}
        )[0]
        onnx_error = float(np.max(np.abs(expected[:1] - actual)))
        assert onnx_error < 1e-4, onnx_error
        robot = env.scene["robot"]
        motor_quantities = (
            (
                "position_error_rad",
                "error_clip_fraction",
                "torque_saturation_fraction",
                "strength",
                "delay_ms",
            )
            if isinstance(robot.actuators[0], CyberDogDelayedActuator)
            else ()
        )
        foot_sensor = env.scene["feet_ground_contact"]
        sites = (
            env.observation_manager.get_term_cfg("critic", "foot_height")
            .params["asset_cfg"]
            .site_ids
        )
        steps = math.ceil(duration / env.step_dt)
        warmup = min(100, steps // 4)
        for name, command in SCENARIOS.items():
            # 直接固定命令缓存，自动重置后也重新设定；观测在命令写入后计算。
            with torch.inference_mode():
                env.reset(seed=seed)
            target = torch.tensor(command, device=device)
            failed = torch.zeros(num_envs, device=device, dtype=torch.bool)
            sums = torch.zeros(10, device=device)
            motor_sums = torch.zeros(len(motor_quantities), device=device)
            reward_names = env.reward_manager.active_terms
            reward_integrals = torch.zeros(len(reward_names), device=device)
            discounted_rewards = torch.zeros_like(reward_integrals)
            reconciliation_error = torch.zeros((), device=device)
            height_squared_error = torch.zeros((), device=device)
            count = 0
            with torch.inference_mode():
                for step in range(steps):
                    env.command_manager.get_command("twist")[:] = target
                    obs = wrapped.get_observations()
                    if policy_command_gain != 1.0:
                        # 仅用于动力学/奖励诊断；任务指令及评分保持原值。
                        obs = obs.clone()
                        obs["actor"][:, 6:9] *= policy_command_gain
                    actions = policy(obs)
                    _, reward, dones, _ = wrapped.step(actions)
                    failed |= dones.bool()
                    assert (
                        torch.isfinite(actions).all() and torch.isfinite(reward).all()
                    )
                    # MJLab 1.2.0 的该缓存保存 weight * raw，尚未乘 dt。
                    contributions = env.reward_manager._step_reward * env.step_dt
                    reconciliation_error = torch.maximum(
                        reconciliation_error,
                        (contributions.sum(dim=1) - reward).abs().max(),
                    )
                    mean_contributions = contributions.mean(dim=0)
                    reward_integrals += mean_contributions
                    discounted_rewards += (
                        agent.algorithm.gamma**step * mean_contributions
                    )
                    if step < warmup:
                        continue
                    actual = robot.data.root_link_lin_vel_b
                    angular = robot.data.root_link_ang_vel_b
                    contact = foot_sensor.data.found > 0
                    foot_speed = robot.data.site_lin_vel_w[:, sites, :2].norm(dim=-1)
                    tilt = torch.acos(
                        torch.clamp(-robot.data.projected_gravity_b[:, 2], -1, 1)
                    )
                    torque = robot.data.actuator_force
                    height = (
                        robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
                    )
                    if height_target is not None:
                        height_squared_error += (height - height_target).square().mean()
                    sums += torch.stack(
                        [
                            actual[:, 0].mean(),
                            actual[:, 1].mean(),
                            angular[:, 2].mean(),
                            ((actual[:, :2] - target[:2]) ** 2).sum(dim=1).mean(),
                            ((angular[:, 2] - target[2]) ** 2).mean(),
                            tilt.mean(),
                            height.mean(),
                            (foot_speed * contact).sum() / contact.sum().clamp(min=1),
                            (torque.abs() > 11.9).float().mean(),
                            reward.mean(),
                        ]
                    )
                    count += 1
                    for index, quantity in enumerate(motor_quantities):
                        motor_sums[index] += motor_diagnostic(env, quantity).mean()
            values = (sums / count).cpu().tolist()
            result = {
                "motor_metrics_last_substep_mean": dict(
                    zip(motor_quantities, (motor_sums / count).cpu().tolist())
                ),
                "command": command,
                "mean_velocity": values[:3],
                "xy_rmse_m_s": math.sqrt(values[3]),
                "yaw_rmse_rad_s": math.sqrt(values[4]),
                "mean_tilt_deg": math.degrees(values[5]),
                "mean_base_height_m": values[6],
                "contact_slip_m_s": values[7],
                "torque_saturation_fraction": values[8],
                "survival_fraction": float((~failed).float().mean()),
                "reward_integrals": dict(
                    zip(reward_names, reward_integrals.cpu().tolist())
                ),
                "discounted_reward_integrals": dict(
                    zip(reward_names, discounted_rewards.cpu().tolist())
                ),
                "reward_reconciliation_max_abs_error": float(reconciliation_error),
            }
            assert result["reward_reconciliation_max_abs_error"] < 1e-5
            speed_squared = command[0] ** 2 + command[1] ** 2
            tracking_ratio = (
                (values[0] * command[0] + values[1] * command[1]) / speed_squared
                if speed_squared > 0
                else values[2] / command[2]
                if command[2]
                else 1.0
            )
            result["motion_tracking_ratio"] = tracking_ratio
            # 初版 Flat 验收线提前固定，避免事后仅挑选高回报检查点。
            result["passed"] = (
                result["survival_fraction"] >= 0.95
                and result["xy_rmse_m_s"] < (0.10 if name == "stand" else 0.20)
                and result["yaw_rmse_rad_s"] < 0.25
                and result["mean_tilt_deg"] < 10.0
                and result["contact_slip_m_s"] < 0.15
                and 0.6 <= tracking_ratio <= 1.4
            )
            if height_target is not None:
                result["base_height_target_m"] = height_target
                result["base_height_rmse_m"] = math.sqrt(
                    float(height_squared_error) / count
                )
                result["height_passed"] = abs(
                    result["mean_base_height_m"] - height_target
                ) <= (0.01 if name == "stand" else 0.015) and result[
                    "base_height_rmse_m"
                ] <= (0.015 if name == "stand" else 0.025)
                result["passed"] &= result["height_passed"]
            results[name] = result
            print(json.dumps({name: result}, ensure_ascii=False), flush=True)
    finally:
        env.close()
    report = {
        "task": task,
        "randomized": randomized,
        "actuator": actuator_metadata(cfg),
        "checkpoint": str(checkpoint_file.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_file.read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": seed,
        "diagnostic_only": policy_command_gain != 1.0,
        "policy_command_gain": policy_command_gain,
        "num_envs": num_envs,
        "duration_s": duration,
        "warmup_steps": warmup,
        "reward_discount_gamma": agent.algorithm.gamma,
        "reward_weights": {name: term.weight for name, term in cfg.rewards.items()},
        "onnx_max_abs_error": onnx_error,
        "onnx_path": str(export_dir / "policy.onnx"),
        "scenarios": results,
        "passed": policy_command_gain == 1.0
        and all(r["passed"] for r in results.values()),
    }
    output = output or checkpoint_file.with_suffix(".evaluation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"评估写入 {output}，全部通过：{report['passed']}", flush=True)


if __name__ == "__main__":
    tyro.cli(evaluate)
