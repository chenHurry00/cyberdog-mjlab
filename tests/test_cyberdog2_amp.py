"""AMP 时间边界、奖励预算、终态替换与优化/续训回归。"""

# ruff: noqa: E402

import sys
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import quat_apply, quat_mul
from tensordict import TensorDict

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.tasks.amp.rl.amp_features import multi_body_state, quaternion_slerp
from cyberdog_mjlab.tasks.amp.rl.amp_ppo import AMPPPO
from cyberdog_mjlab.tasks.amp.rl.discriminator import Discriminator
from cyberdog_mjlab.tasks.amp.rl.motion_loader import CyberDog2MotionLoader, MotionCfg


class AmpDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = CyberDog2MotionLoader(
            MotionCfg(preload_transitions=False), 0.02, "cpu"
        )

    def test_default_selection_and_no_cross_clip_transition(self):
        loader = self.loader
        self.assertEqual(len(loader.motion_files), 7)
        self.assertEqual(loader.observation_dim, 195)
        self.assertTrue(all("fast" not in p.name for p in loader.motion_files))
        clips, times = loader.sample_times(10000)
        self.assertTrue((times >= 0).all())
        self.assertTrue((times + 0.02 <= loader.durations[clips] + 1e-6).all())
        current, after = loader.sample(64)
        self.assertEqual(current.shape, (64, 195))
        self.assertTrue(torch.isfinite(current).all() and torch.isfinite(after).all())
        clip = torch.arange(len(loader.motion_files))
        frame = torch.minimum(loader.lengths - 1, torch.full_like(loader.lengths, 5))
        encoded = loader.get_amp_frame_at_time_batch(clip, frame / loader.fps)
        torch.testing.assert_close(
            encoded, loader.states[loader.offsets + frame], atol=1e-6, rtol=1e-5
        )
        with self.assertRaisesRegex(ValueError, "FPS"):
            CyberDog2MotionLoader(MotionCfg(preload_transitions=False), 0.01, "cpu")

    def test_encoding_is_invariant_to_world_translation_and_rotation(self):
        bodies = self.loader.body_states[:8]
        p, q, v, w = (
            bodies[..., :3],
            bodies[..., 3:7],
            bodies[..., 7:10],
            bodies[..., 10:13],
        )
        rotation = torch.tensor([0.8660254, 0, 0, 0.5]).expand_as(q)
        shifted = quat_apply(rotation, p) + torch.tensor([3.0, -2.0, 0.7])
        new_q, new_v, new_w = (
            quat_mul(rotation, q),
            quat_apply(rotation, v),
            quat_apply(rotation, w),
        )
        original = multi_body_state(p, q, v, w, p[:, 0], q[:, 0])
        rotated = multi_body_state(
            shifted, new_q, new_v, new_w, shifted[:, 0], new_q[:, 0]
        )
        torch.testing.assert_close(original, rotated, atol=2e-6, rtol=1e-5)
        # q/-q 是同一个姿态，插值不能经过零四元数。
        midpoint = quaternion_slerp(q, -q, torch.full((8, 1, 1), 0.5))
        torch.testing.assert_close(midpoint.abs(), q.abs(), atol=1e-6, rtol=1e-5)


class AmpAlgorithmTest(unittest.TestCase):
    def make_algorithm(self):
        dataset = CyberDog2MotionLoader(
            MotionCfg(preload_transitions=False), 0.02, "cpu"
        )
        cfg = asdict(load_rl_cfg("CyberDog2-AMP-Flat"))
        cfg["multi_gpu"] = None
        cfg["num_steps_per_env"] = 4
        cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
        cfg["algorithm"]["amp_cfg"].update(
            amp_discr_hidden_dims=(32, 16), amp_replay_buffer_size=128
        )
        for key in ("actor", "critic"):
            cfg[key]["hidden_dims"] = (32,)
            for optional in ("cnn_cfg", "distribution_cfg"):
                if cfg[key].get(optional) is None:
                    cfg[key].pop(optional, None)
        obs = TensorDict(
            {
                "actor": torch.randn(4, 45),
                "critic": torch.randn(4, 72),
                "amp": dataset.states[:4].clone(),
            },
            batch_size=[4],
        )
        env = SimpleNamespace(
            num_envs=4,
            num_actions=12,
            unwrapped=SimpleNamespace(motion_dataset=dataset),
        )
        algorithm = AMPPPO.construct_algorithm(obs, env, cfg, "cpu")
        return algorithm, obs

    def test_reward_budget_and_terminal_replacement(self):
        discriminator = Discriminator(390, 0.2, (16,), 0.8)
        for parameter in discriminator.parameters():
            parameter.data.zero_()
        state = torch.zeros(4, 195)
        task = torch.tensor([0.1, -0.2, 0.3, -4.0])
        mixed, amp, _ = discriminator.predict_amp_reward(state, state, task)
        torch.testing.assert_close(amp, torch.full((4,), 0.15))
        torch.testing.assert_close(mixed, 0.8 * task + 0.2 * amp)
        algorithm, obs = self.make_algorithm()
        algorithm.act(obs)
        terminal = obs["amp"] + 0.2
        after_reset = obs.clone()
        after_reset["amp"][0] = 99
        done = torch.tensor([1, 0, 0, 0])
        extras = {
            "terminal_amp_state": terminal,
            "terminal_amp_mask": done.bool(),
            "time_outs": torch.zeros(4),
        }
        algorithm.process_env_step(after_reset, task, done, extras)
        torch.testing.assert_close(
            algorithm.amp_replay_buffer.next_states[0], terminal[0]
        )
        components = algorithm.get_reward_components()
        torch.testing.assert_close(
            components["mixed"],
            components["task_weighted"] + components["amp_weighted"],
        )
        algorithm.act(obs)
        with self.assertRaisesRegex(RuntimeError, "terminal"):
            algorithm.process_env_step(after_reset, task, done, {})

    def test_real_update_changes_models_and_restores_amp_state(self):
        algorithm, obs = self.make_algorithm()
        old_actor = deepcopy(algorithm.actor.state_dict())
        old_discriminator = deepcopy(algorithm.discriminator.state_dict())
        for _ in range(4):
            algorithm.act(obs)
            algorithm.process_env_step(obs, torch.full((4,), 0.1), torch.zeros(4), {})
        algorithm.compute_returns(obs)
        metrics = algorithm.update()
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
        self.assertTrue(
            any(
                not torch.equal(value, old_actor[key])
                for key, value in algorithm.actor.state_dict().items()
            )
        )
        self.assertTrue(
            any(
                not torch.equal(value, old_discriminator[key])
                for key, value in algorithm.discriminator.state_dict().items()
            )
        )
        self.assertGreater(algorithm.amp_normalizer.count.item(), 0)
        saved = algorithm.save()
        saved["optimizer_state_dict"]["param_groups"][0]["lr"] = 0.0003
        restored, _ = self.make_algorithm()
        restored.load(saved, None, True)
        self.assertEqual(restored.learning_rate, 0.0003)
        torch.testing.assert_close(
            restored.amp_normalizer.mean, algorithm.amp_normalizer.mean
        )
        incompatible = deepcopy(saved)
        incompatible["amp_observation_spec"]["anchor_name"] = "base_link"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            restored.load(incompatible, None, True)
        # 仅 actor 加载允许独立回放，不能要求完整判别器状态。
        restored.load(
            {"actor_state_dict": saved["actor_state_dict"]}, {"actor": True}, True
        )

    def test_task_keeps_flat_separate(self):
        flat = load_env_cfg("CyberDog2-Flat")
        amp = load_env_cfg("CyberDog2-AMP-Flat")
        self.assertIn("phase", flat.observations["actor"].terms)
        self.assertNotIn("phase", amp.observations["actor"].terms)
        self.assertIn("foot_gait", flat.rewards)
        self.assertNotIn("foot_gait", amp.rewards)
        self.assertNotIn("foot_clearance", amp.rewards)
        self.assertEqual(amp.motion.motion_dir, "")


if __name__ == "__main__":
    unittest.main()
