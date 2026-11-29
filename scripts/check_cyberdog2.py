#!/usr/bin/env python3
"""验证真实 MJLab 环境的动作、接触、奖励、重置和终止接口。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.robot import EXPECTED_MASS, FOOT_GEOM_NAMES, JOINT_NAMES, LEG_NAMES
from cyberdog_mjlab.tasks.mdp.rewards import joint_acc_control_l2


def check(
    device: str = "cuda:0",
    num_envs: int = 16,
    steps: int = 150,
    task: str = "CyberDog2-Flat",
) -> None:
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = 1.0
    cfg.sim.nan_guard.enabled = True
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        assert tuple(robot.joint_names) == JOINT_NAMES
        assert env.action_manager.total_action_dim == 12
        assert obs["actor"].shape == (num_envs, 47)
        assert obs["critic"].shape == (num_envs, 74)
        assert "height_scan" not in env.observation_manager.active_terms["actor"]
        assert np.isclose(env.sim.mj_model.body_mass.sum(), EXPECTED_MASS)
        assert len(env.sim.mj_model.actuator_trnid) == 12
        controlled_joints = tuple(
            env.sim.mj_model.joint(joint_id).name.split("/")[-1]
            for joint_id in env.sim.mj_model.actuator_trnid[:, 0]
        )
        assert controlled_joints == JOINT_NAMES, controlled_joints
        foot_sensor = env.scene["feet_ground_contact"]
        # 接触顺序需要与足高/足滑的 site 顺序完全一致。
        primary_names = list(
            dict.fromkeys(slot.primary_name for slot in foot_sensor._slots)
        )
        assert [name.split("/")[-1] for name in primary_names] == list(
            FOOT_GEOM_NAMES
        ), primary_names
        resolved_sites = env.observation_manager.get_term_cfg(
            "critic", "foot_height"
        ).params["asset_cfg"]
        assert tuple(np.asarray(robot.site_names)[resolved_sites.site_ids]) == LEG_NAMES
        assert torch.allclose(robot.data.default_joint_pos, robot.data.joint_pos)
        action_term = env.action_manager.get_term("joint_pos")
        zero = torch.zeros((num_envs, 12), device=device)
        action_term.process_actions(zero)
        assert torch.allclose(
            action_term._processed_actions, robot.data.default_joint_pos
        )
        action_term.process_actions(torch.ones_like(zero))
        assert torch.allclose(
            action_term._processed_actions, robot.data.default_joint_pos + 0.25
        )
        timeout_count = 0
        failure_count = 0
        contact_seen = torch.zeros(4, dtype=torch.bool, device=device)
        for _ in range(steps):
            obs, reward, terminated, truncated, _ = env.step(zero)
            for tensor in (
                *obs.values(),
                reward,
                robot.data.joint_pos,
                robot.data.joint_vel,
            ):
                assert torch.isfinite(tensor).all()
            # 上游可能清零非有限奖励；直接检查原始项，避免 NaN 被掩盖。
            for name in env.reward_manager.active_terms:
                term = env.reward_manager.get_term_cfg(name)
                if isinstance(term.func, joint_acc_control_l2):
                    # 此项已在 reward manager 更新过历史，重复调用会覆盖下步基准。
                    continue
                assert torch.isfinite(term.func(env, **term.params)).all(), name
            expected_reward = env.reward_manager._step_reward.sum(dim=1) * env.step_dt
            assert torch.allclose(reward, expected_reward, atol=1e-6)
            contact_seen |= (foot_sensor.data.found > 0).any(dim=0)
            timeout_count += int(truncated.sum())
            failure_count += int(terminated.sum())
        assert contact_seen.all(), contact_seen
        assert timeout_count > 0
        assert failure_count == 0, failure_count
        # 强制翻转一个环境，验证失败与超时可区分。
        state = torch.cat(
            (
                robot.data.root_link_pos_w,
                robot.data.root_link_quat_w,
                robot.data.root_link_lin_vel_w,
                robot.data.root_link_ang_vel_w,
            ),
            dim=-1,
        )[:1].clone()
        state[:, 3:7] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=device)
        robot.write_root_state_to_sim(state, env_ids=torch.tensor([0], device=device))
        env.sim.forward()
        env.termination_manager.compute()
        assert env.termination_manager.get_term("fell_over")[0]
        print(
            json.dumps(
                {
                    "task": task,
                    "actor_dim": 47,
                    "critic_dim": 74,
                    "action_dim": 12,
                    "mass_kg": float(env.sim.mj_model.body_mass.sum()),
                    "contact_order": primary_names,
                    "all_feet_detected": bool(contact_seen.all()),
                    "timeouts": timeout_count,
                    "failures": failure_count,
                    "reward_dt": env.step_dt,
                    "steps": steps,
                },
                indent=2,
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    tyro.cli(check)
