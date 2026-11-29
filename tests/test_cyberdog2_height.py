"""验证唯一 Flat、站姿高度、历史检查点恢复与 AMP 隔离。"""

# ruff: noqa: E402

import sys
import tempfile
import unittest
from contextlib import chdir
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mujoco
import numpy as np
import torch
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.robot import DEFAULT_JOINT_POS, JOINT_NAMES, LEG_NAMES, get_spec
from cyberdog_mjlab.tasks.amp.rl.motion_loader import CyberDog2MotionLoader
from cyberdog_mjlab.tasks.checkpoint_config import load_checkpoint_config
from cyberdog_mjlab.tasks.env_cfg import cyberdog2_base_env_cfg
from cyberdog_mjlab.tasks.mdp.metrics import base_height_m
from cyberdog_mjlab.tasks.mdp.rewards import base_height_error_l2
from cyberdog_mjlab.tasks.stance_cfg import STANDING_JOINT_POS, TARGET_HEIGHT


class HeightTaskTest(unittest.TestCase):
    def test_amp25_uses_low_experts_and_pose_without_changing_old_amp(self):
        original = load_env_cfg("CyberDog2-AMP-Flat")
        low = load_env_cfg("CyberDog2-AMP-Flat-25cm")
        self.assertEqual(set(low.rewards), set(original.rewards) | {"base_height"})
        self.assertEqual(low.observations, original.observations)
        for name, term in original.rewards.items():
            self.assertEqual(term, low.rewards[name])
        self.assertEqual(
            tuple(low.scene.entities["robot"].init_state.joint_pos.values()),
            STANDING_JOINT_POS,
        )
        self.assertEqual(original.motion.motion_dir, "")
        self.assertEqual(
            load_rl_cfg("CyberDog2-AMP-Flat-25cm").experiment_name,
            "cyberdog2_amp_flat25",
        )
        low.motion.preload_transitions = False
        # 回放/续训不依赖原训练机路径或当前工作目录。
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            dataset = CyberDog2MotionLoader(low.motion, 0.02, "cpu")
        self.assertEqual(len(dataset.motion_files), 7)
        self.assertEqual(dataset.observation_dim, 195)
        for start, length in zip(dataset.offsets, dataset.lengths):
            heights = dataset.body_states[start : start + length, 0, 2]
            self.assertAlmostEqual(float(heights.mean()), TARGET_HEIGHT, places=6)

    def test_geometric_stance_matches_25cm_and_reset_clearance(self):
        model = get_spec().compile()
        data = mujoco.MjData(model)
        data.qpos[:7] = [0, 0, TARGET_HEIGHT, 1, 0, 0, 0]
        data.qpos[7:] = STANDING_JOINT_POS
        mujoco.mj_forward(model, data)
        for leg in LEG_NAMES:
            self.assertAlmostEqual(
                data.site_xpos[model.site(leg).id, 2], 0.019, places=10
            )
        lower, upper = model.jnt_range[1:].T
        self.assertGreater(
            np.minimum(data.qpos[7:] - lower, upper - data.qpos[7:]).min(), 0.5
        )
        cfg = load_env_cfg("CyberDog2-Flat")
        initial = cfg.scene.entities["robot"].init_state
        self.assertAlmostEqual(initial.pos[2] - TARGET_HEIGHT, 0.004)
        self.assertEqual(
            tuple(initial.joint_pos[name] for name in JOINT_NAMES), STANDING_JOINT_POS
        )

    def test_height_reward_prefers_target_and_is_origin_invariant(self):
        origins = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 0, -2]], dtype=torch.float32)
        root = origins.clone()
        root[:, 2] += torch.tensor([0.25, 0.225, 0.275])

        class Scene(dict):
            env_origins = origins

        env = SimpleNamespace(
            scene=Scene(
                robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=root))
            )
        )
        cost = base_height_error_l2(env, target_height=0.25, std=0.025)
        # MetricsManager 按环境累计再汇总，此处不能提前取全局平均。
        torch.testing.assert_close(
            base_height_m(env), torch.tensor([0.25, 0.225, 0.275])
        )
        torch.testing.assert_close(
            cost, torch.tensor([0, 1, 1], dtype=torch.float32), atol=1e-5, rtol=1e-5
        )
        contribution = -0.5 * cost * 0.02
        self.assertGreater(contribution[0], contribution[1])
        self.assertAlmostEqual(float(contribution[1]), -0.01, places=6)

    def test_flat_is_unique_and_amp_keeps_original_pose(self):
        self.assertEqual(
            [task for task in list_tasks() if task.startswith("CyberDog2-Flat")],
            ["CyberDog2-Flat"],
        )
        with self.assertRaises(KeyError):
            load_env_cfg("CyberDog2-Flat-25cm")
        original = cyberdog2_base_env_cfg()
        amp = load_env_cfg("CyberDog2-AMP-Flat")
        low = load_env_cfg("CyberDog2-Flat")
        self.assertEqual(set(low.rewards), set(original.rewards) | {"base_height"})
        self.assertEqual(set(low.observations), set(original.observations))
        for cfg in (original, amp):
            self.assertNotIn("base_height", cfg.rewards)
            self.assertEqual(
                tuple(cfg.scene.entities["robot"].init_state.joint_pos.values()),
                DEFAULT_JOINT_POS,
            )
        for name, term in original.rewards.items():
            if name == "joint_acc_l2":
                from cyberdog_mjlab.tasks.mdp.rewards import joint_acc_control_l2

                self.assertEqual(term, amp.rewards[name])
                self.assertIs(low.rewards[name].func, joint_acc_control_l2)
                self.assertEqual(term.weight, low.rewards[name].weight)
            else:
                self.assertEqual(term, low.rewards[name])
        self.assertEqual(
            load_env_cfg("CyberDog2-Flat", play=True)
            .scene.entities["robot"]
            .init_state,
            low.scene.entities["robot"].init_state,
        )
        runner = load_rl_cfg("CyberDog2-Flat")
        self.assertEqual(runner.experiment_name, "cyberdog2_flat")
        self.assertEqual((runner.max_iterations, runner.save_interval), (4001, 500))

    def test_checkpoint_restores_low_pose_and_height_reward(self):
        for task in ("CyberDog2-Flat", "CyberDog2-AMP-Flat-25cm"):
            with self.subTest(task=task):
                cfg, agent = load_env_cfg(task), load_rl_cfg(task)
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    dump_yaml(root / "params" / "env.yaml", asdict(cfg))
                    dump_yaml(root / "params" / "agent.yaml", asdict(agent))
                    restored, _ = load_checkpoint_config(root / "model_0.pt", task=task)
                self.assertEqual(
                    restored.scene.entities["robot"].init_state,
                    cfg.scene.entities["robot"].init_state,
                )
                self.assertEqual(
                    restored.rewards["base_height"], cfg.rewards["base_height"]
                )
                if hasattr(cfg, "motion"):
                    self.assertEqual(restored.motion.motion_dir, cfg.motion.motion_dir)

    def test_single_flat_restores_both_historical_stances_from_yaml(self):
        for cfg, experiment in (
            (cyberdog2_base_env_cfg(), "cyberdog2_flat"),
            (load_env_cfg("CyberDog2-Flat"), "cyberdog2_flat25"),
        ):
            with self.subTest(experiment=experiment):
                agent = load_rl_cfg("CyberDog2-Flat")
                agent.experiment_name = experiment
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    dump_yaml(root / "params" / "env.yaml", asdict(cfg))
                    dump_yaml(root / "params" / "agent.yaml", asdict(agent))
                    restored, restored_agent = load_checkpoint_config(
                        root / "model_0.pt"
                    )
                self.assertEqual(
                    restored.scene.entities["robot"].init_state,
                    cfg.scene.entities["robot"].init_state,
                )
                self.assertEqual(set(restored.rewards), set(cfg.rewards))
                self.assertEqual(restored_agent.experiment_name, experiment)


if __name__ == "__main__":
    unittest.main()
