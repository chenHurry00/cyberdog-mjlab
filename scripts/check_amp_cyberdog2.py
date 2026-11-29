#!/usr/bin/env python3
"""在真实 GPU 环境验证 AMP 特征接线、终止前状态和奖励汇总。"""

# ruff: noqa: E402

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MUJOCO_GL", "disable")

import torch
import tyro
from mjlab.tasks.registry import load_env_cfg

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.tasks.amp.observations import amp_state


def main(device: str = "cuda:0", num_envs: int = 16, task: str = "CyberDog2-AMP-Flat"):
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = 0.08
    cfg.sim.nan_guard.enabled = True
    env = cfg.class_type(cfg=cfg, device=device)
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (num_envs, 45)
        assert obs["critic"].shape == (num_envs, 72)
        assert obs["amp"].shape == (num_envs, 195)
        assert env.action_manager.total_action_dim == 12
        # 将若干专家帧写入真实场景，检查 link 位姿/世界速度与编码约定。
        dataset = env.motion_dataset
        samples = torch.linspace(
            0, len(dataset.states) - 1, num_envs, device=device
        ).long()
        bodies = dataset.body_states[samples]
        robot = env.scene["robot"]
        roots = bodies[:, 0].clone()
        roots[:, :3] += env.scene.env_origins
        joint_pos, joint_vel = [], []
        for sample in samples.cpu().tolist():
            clip = (
                int(
                    torch.searchsorted(
                        dataset.offsets, torch.tensor(sample, device=device), right=True
                    )
                )
                - 1
            )
            frame = sample - int(dataset.offsets[clip])
            import numpy as np

            with np.load(dataset.motion_files[clip], allow_pickle=False) as data:
                joint_pos.append(data["joint_pos"][frame])
                joint_vel.append(data["joint_vel"][frame])
        robot.write_root_state_to_sim(roots)
        robot.write_joint_state_to_sim(
            torch.tensor(np.asarray(joint_pos), device=device),
            torch.tensor(np.asarray(joint_vel), device=device),
        )
        env.sim.forward()
        observed = amp_state(env)
        feature_error = float((observed - dataset.states[samples]).abs().max())
        error = (observed - dataset.states[samples]).abs()
        print(
            json.dumps(
                {
                    "task": task,
                    "feature_errors": {
                        "position": float(error[:, :39].max()),
                        "orientation": float(error[:, 39:117].max()),
                        "linear_velocity": float(error[:, 117:156].max()),
                        "angular_velocity": float(error[:, 156:].max()),
                    },
                    "samples": samples.cpu().tolist(),
                    "per_sample_max": error.max(dim=1).values.cpu().tolist(),
                }
            ),
            flush=True,
        )
        # 数据和在线场景必须采用同一个瞬时 link 速度约定。
        assert feature_error < 1e-4, feature_error
        env.reset()
        action = torch.zeros(num_envs, 12, device=device)
        timeouts = 0
        for _ in range(20):
            obs, rewards, terminated, truncated, extras = env.step(action)
            dones = terminated | truncated
            assert torch.equal(extras["terminal_amp_mask"], dones)
            assert torch.isfinite(extras["terminal_amp_state"]).all()
            assert all(torch.isfinite(value).all() for value in obs.values())
            expected = env.reward_manager._step_reward.sum(dim=1) * env.step_dt
            assert torch.allclose(rewards, expected, atol=1e-6)
            timeouts += int(truncated.sum())
        assert timeouts > 0
        root = robot.data.default_root_state[:1].clone()
        root[:, :3] += env.scene.env_origins[:1]
        root[:, 2] = 0.6
        root[:, 3:7] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=device)
        ids = torch.tensor([0], device=device)
        robot.write_root_state_to_sim(root, env_ids=ids)
        env.sim.forward()
        obs, _, terminated, truncated, extras = env.step(action)
        assert terminated[0]
        assert torch.equal(extras["terminal_amp_mask"], terminated | truncated)
        terminal_difference = float(
            (extras["terminal_amp_state"][0] - obs["amp"][0]).abs().max()
        )
        assert terminal_difference > 1e-3, terminal_difference
        print(
            json.dumps(
                {
                    "actor": 45,
                    "critic": 72,
                    "action": 12,
                    "amp_state": 195,
                    "expert_rollout_feature_max_error": feature_error,
                    "timeouts": timeouts,
                    "terminal_reset_difference": terminal_difference,
                    "passed": True,
                },
                indent=2,
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    tyro.cli(main)
