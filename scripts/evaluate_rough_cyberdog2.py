#!/usr/bin/env python3
"""按地形类型评估首个回合，避免自动重置掩盖失败。"""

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

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_runner_cls
from mjlab.terrains import TerrainEntityCfg

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.robot import LEG_NAMES
from cyberdog_mjlab.tasks.checkpoint_config import load_checkpoint_config
from cyberdog_mjlab.tasks.mdp import terrain
from cyberdog_mjlab.tasks.mdp.metrics import motor_diagnostic
from cyberdog_mjlab.tasks.rough_cfg import FOOT_TERRAIN_SENSORS, TERRAIN_COLUMNS

SCENARIOS = {
    "stand": (0.0, 0.0, 0.0),
    "forward_0.1": (0.1, 0.0, 0.0),
    "forward_0.3": (0.3, 0.0, 0.0),
    "backward": (-0.2, 0.0, 0.0),
    "left": (0.0, 0.15, 0.0),
    "right": (0.0, -0.15, 0.0),
    "turn_left": (0.0, 0.0, 0.4),
    "turn_right": (0.0, 0.0, -0.4),
}


def evaluate(
    checkpoint_file: Path,
    output: Path,
    device: str = "cuda:0",
    num_envs: int = 100,
    duration: float = 20.0,
    seed: int = 2026,
    randomized: bool = False,
    flat: bool = False,
    scenarios: tuple[str, ...] = tuple(SCENARIOS),
    terrain_level: int = 0,
):
    if num_envs < 10 or duration <= 2 or not scenarios:
        raise ValueError("至少10环境、超过2秒，且必须选择评估场景")
    if any(name not in SCENARIOS for name in scenarios):
        raise ValueError(f"未知场景；可用项：{tuple(SCENARIOS)}")
    cfg, agent = load_checkpoint_config(
        checkpoint_file, task="CyberDog2-Rough", randomized=randomized
    )
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = duration + 1.0
    cfg.sim.nan_guard.enabled = True
    # 固定等级评估不能因上一场景的reset而推进训练课程。
    cfg.curriculum = {}
    if cfg.scene.terrain.terrain_generator.num_cols != len(TERRAIN_COLUMNS):
        raise ValueError("评估地形列与类型映射不一致")
    if not 0 <= terrain_level < cfg.scene.terrain.terrain_generator.num_rows:
        raise ValueError("terrain_level 超出该检查点地形等级范围")
    if flat:
        cfg.scene.terrain = TerrainEntityCfg(terrain_type="plane")
        cfg.terminations.pop("patch_boundary", None)
    else:
        # 仅用于固定图块评估，避免把邻接图块的数据归入当前测试类型。
        cfg.terminations["patch_boundary"] = TerminationTermCfg(
            func=terrain.patch_boundary, time_out=True
        )
    cfg.events["reset_base"].params["pose_range"] = {"yaw": (0.0, 0.0)}
    cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
    cfg.commands["twist"].resampling_time_range = (1e9, 1e9)
    cfg.commands["twist"].rel_standing_envs = 0.0
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    results = {}
    try:
        if not flat:
            ground = env.scene.terrain
            ground.terrain_levels[:] = terrain_level
            ground.env_origins[:] = ground.terrain_origins[
                terrain_level, ground.terrain_types
            ]
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = load_runner_cls("CyberDog2-Rough")(
            wrapped, asdict(agent), device=device
        )
        runner.load(str(checkpoint_file), load_cfg={"actor": True}, map_location=device)
        policy = runner.get_inference_policy(device=device)
        robot = env.scene["robot"]
        site_ids = robot.find_sites(LEG_NAMES, preserve_order=True)[0]
        labels = ("flat",) if flat else tuple(dict.fromkeys(TERRAIN_COLUMNS))
        with torch.inference_mode():
            for name in scenarios:
                env.reset(seed=seed)
                command = torch.tensor(SCENARIOS[name], device=device)
                start = robot.data.root_link_pos_w[:, :2].clone()
                active = torch.ones(num_envs, dtype=torch.bool, device=device)
                failed = ~active
                sums = torch.zeros(num_envs, 8, device=device)
                counts = torch.zeros(num_envs, device=device)
                max_progress = torch.zeros(num_envs, device=device)
                reconciliation_error = 0.0
                for step in range(math.ceil(duration / env.step_dt)):
                    env.command_manager.get_command("twist")[:] = command
                    velocity = robot.data.root_link_lin_vel_b
                    angular = robot.data.root_link_ang_vel_b
                    displacement = robot.data.root_link_pos_w[:, :2] - start
                    speed = command[:2].norm()
                    if float(speed) > 0:
                        progress = (displacement * command[:2]).sum(-1) / speed
                        max_progress = torch.where(
                            active, torch.maximum(max_progress, progress), max_progress
                        )
                    if step >= 100:
                        contact = env.scene["feet_ground_contact"].data.found > 0
                        slip = robot.data.site_lin_vel_w[:, site_ids, :2].norm(dim=-1)
                        values = torch.stack(
                            [
                                (velocity[:, :2] - command[:2]).square().sum(-1),
                                (angular[:, 2] - command[2]).square(),
                                terrain.base_height(env),
                                terrain.calf_contact(env),
                                terrain.ray_miss_fraction(
                                    env,
                                    ("terrain_scan", "base_terrain")
                                    + FOOT_TERRAIN_SENSORS,
                                ),
                                motor_diagnostic(env, "error_clip_fraction"),
                                motor_diagnostic(env, "torque_saturation_fraction"),
                                (slip * contact).sum(-1) / contact.sum(-1).clamp_min(1),
                            ],
                            dim=-1,
                        )
                        sums += values * active[:, None]
                        counts += active
                    action = policy(wrapped.get_observations())
                    _, reward, done, info = wrapped.step(action)
                    if not (
                        torch.isfinite(action).all() and torch.isfinite(reward).all()
                    ):
                        raise RuntimeError("评估出现非有限值")
                    error = (
                        (env.reward_manager._step_reward.sum(1) * env.step_dt - reward)
                        .abs()
                        .max()
                    )
                    reconciliation_error = max(reconciliation_error, float(error))
                    time_out = info["time_outs"].bool()
                    failed |= active & done.bool() & ~time_out
                    active &= ~done.bool()
                averages = sums / counts[:, None].clamp_min(1)
                rows = {}
                for label in labels:
                    mask = (
                        torch.ones_like(active)
                        if flat
                        else torch.tensor(
                            [
                                TERRAIN_COLUMNS[int(i)] == label
                                for i in env.scene.terrain.terrain_types.cpu()
                            ],
                            device=device,
                        )
                    )
                    values = averages[mask].mean(0).cpu().tolist()
                    minimum_progress = min(
                        1.0, float(command[:2].norm()) * duration * 0.5
                    )
                    progress_ok = max_progress[mask] >= minimum_progress
                    row = {
                        "num_envs": int(mask.sum()),
                        "survival_fraction": float((~failed[mask]).float().mean()),
                        "progress_fraction": float(progress_ok.float().mean()),
                        "mean_max_progress_m": float(max_progress[mask].mean()),
                        "xy_rmse_m_s": math.sqrt(values[0]),
                        "yaw_rmse_rad_s": math.sqrt(values[1]),
                        "base_height_m": values[2],
                        "calf_contact_fraction": values[3],
                        "ray_miss_fraction": values[4],
                        "error_clip_fraction": values[5],
                        "torque_saturation_fraction": values[6],
                        "contact_slip_m_s": values[7],
                    }
                    row["passed"] = (
                        row["survival_fraction"] >= 0.95
                        and row["progress_fraction"] >= 0.95
                        and row["xy_rmse_m_s"] < 0.2
                        and row["yaw_rmse_rad_s"] < 0.3
                        and row["ray_miss_fraction"] < 0.01
                        and 0.18 < row["base_height_m"] < 0.32
                    )
                    rows[label] = row
                if reconciliation_error >= 1e-5:
                    raise RuntimeError(f"奖励分项不守恒：{reconciliation_error}")
                results[name] = {
                    "command": SCENARIOS[name],
                    "terrains": rows,
                    "reward_reconciliation_max_error": reconciliation_error,
                }
                print(json.dumps({name: results[name]}, ensure_ascii=False), flush=True)
    finally:
        env.close()
    report = {
        "checkpoint": str(checkpoint_file.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_file.read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": seed,
        "randomized": randomized,
        "flat": flat,
        "terrain_level": terrain_level,
        "duration_s": duration,
        "scenarios": results,
        "passed": all(
            row["passed"]
            for result in results.values()
            for row in result["terrains"].values()
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    tyro.cli(evaluate)
