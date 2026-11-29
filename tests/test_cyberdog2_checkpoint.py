"""回归验证续训状态和检查点配置不会被当前默认值覆盖。"""

# ruff: noqa: E402

import importlib.util
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.tasks.checkpoint_config import load_checkpoint_config
from cyberdog_mjlab.tasks.env_cfg import cyberdog2_base_env_cfg
from cyberdog_mjlab.tasks.runner import VelocityOnPolicyRunner


def _script(name):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class CheckpointConfigTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.checkpoint = self.root / "model_10.pt"
        self.env = load_env_cfg("CyberDog2-Flat")
        self.agent = load_rl_cfg("CyberDog2-Flat")
        self.env.actions["joint_pos"].scale = 0.5
        self.env.sim.mujoco.timestep = 0.004
        self.env.decimation = 5
        self.env.observations["actor"].terms["phase"].params["period"] = 0.8
        self.agent.actor.hidden_dims = (64, 32)
        self.agent.critic.hidden_dims = (32, 16)
        self.agent.clip_actions = 2.0
        dump_yaml(self.root / "params" / "env.yaml", asdict(self.env))
        dump_yaml(self.root / "params" / "agent.yaml", asdict(self.agent))

    def test_restores_control_network_and_play_overrides(self):
        env, agent = load_checkpoint_config(self.checkpoint)
        self.assertEqual(env.actions["joint_pos"].scale, 0.5)
        self.assertEqual(env.sim.mujoco.timestep, 0.004)
        self.assertEqual(env.decimation, 5)
        self.assertEqual(env.observations["actor"].terms["phase"].params["period"], 0.8)
        self.assertEqual(agent.actor.hidden_dims, (64, 32))
        self.assertEqual(agent.critic.hidden_dims, (32, 16))
        self.assertEqual(agent.clip_actions, 2.0)
        self.assertEqual(env.scene.num_envs, 1)
        self.assertFalse(env.observations["actor"].enable_corruption)
        self.assertTrue(all(term.mode == "reset" for term in env.events.values()))
        # 类型和回调也必须保留，不能把 YAML 字典直接交给环境。
        self.assertTrue(callable(env.scene.entities["robot"].spec_fn))
        self.assertEqual(type(env.scene.sensors[0]), type(self.env.scene.sensors[0]))
        self.assertEqual(
            type(env.viewer.origin_type), type(self.env.viewer.origin_type)
        )
        self.assertEqual(
            env.events["reset_base"].params, self.env.events["reset_base"].params
        )

    def test_archived_terminal_finds_parent_params(self):
        env, _ = load_checkpoint_config(self.root / "terminal" / "model_20.pt")
        self.assertEqual(env.actions["joint_pos"].scale, 0.5)

    def test_missing_configs_and_changed_callbacks_fail_explicitly(self):
        with self.assertRaises(FileNotFoundError):
            load_checkpoint_config(self.root / "missing" / "deeper" / "model.pt")
        path = self.root / "params" / "env.yaml"
        path.write_text(
            path.read_text().replace("cyberdog_mjlab.robot.get_spec", "other.model")
        )
        with self.assertRaisesRegex(ValueError, "spec_fn"):
            load_checkpoint_config(self.checkpoint)

    def test_play_and_evaluate_use_saved_config_before_environment_creation(self):
        for name, entry in (
            ("play_cyberdog2", "play"),
            ("evaluate_cyberdog2", "evaluate"),
        ):
            with self.subTest(entry=entry):
                module = _script(name)
                with (
                    patch.object(
                        module,
                        "ManagerBasedRlEnv",
                        side_effect=RuntimeError("captured"),
                    ) as constructor,
                    self.assertRaisesRegex(RuntimeError, "captured"),
                ):
                    getattr(module, entry)(self.checkpoint, device="cpu")
                cfg = constructor.call_args.kwargs["cfg"]
                self.assertEqual(cfg.actions["joint_pos"].scale, 0.5)
                self.assertEqual(cfg.sim.mujoco.timestep, 0.004)
                self.assertEqual(cfg.decimation, 5)

    def test_default_resume_resolves_previous_run(self):
        module = _script("train_cyberdog2")
        cfg = module.TrainConfig(env=self.env, agent=self.agent, device="cpu")
        cfg.agent.resume = True
        log_root = self.root / "logs" / "rsl_rl" / cfg.agent.experiment_name
        previous = log_root / "2000-01-01_00-00-00" / "model_10.pt"
        previous.parent.mkdir(parents=True)
        previous.touch()
        dump_yaml(previous.parent / "params" / "env.yaml", asdict(self.env))
        dump_yaml(previous.parent / "params" / "agent.yaml", asdict(self.agent))
        runner = Mock()
        with (
            patch.object(module, "REPO_ROOT", self.root),
            patch.object(module, "ManagerBasedRlEnv"),
            patch.object(module, "RslRlVecEnvWrapper"),
            patch.object(
                module, "load_runner_cls", return_value=Mock(return_value=runner)
            ),
        ):
            module.train(cfg)
        runner.load.assert_called_once_with(str(previous), map_location="cpu")
        runner.learn.assert_called_once()

    def test_resume_rejects_control_timing_changes_before_creating_environment(self):
        module = _script("train_cyberdog2")
        for field in ("timestep", "decimation"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                env = deepcopy(self.env)
                cfg = module.TrainConfig(env=env, agent=self.agent, device="cpu")
                cfg.agent.resume = True
                previous = (
                    root
                    / "logs/rsl_rl"
                    / cfg.agent.experiment_name
                    / "previous/model_10.pt"
                )
                previous.parent.mkdir(parents=True)
                previous.touch()
                dump_yaml(previous.parent / "params/env.yaml", asdict(env))
                dump_yaml(previous.parent / "params/agent.yaml", asdict(self.agent))
                if field == "timestep":
                    env.sim.mujoco.timestep *= 2
                else:
                    env.decimation *= 2
                with (
                    patch.object(module, "REPO_ROOT", root),
                    patch.object(
                        module,
                        "ManagerBasedRlEnv",
                        side_effect=AssertionError("不应构造环境"),
                    ) as constructor,
                    self.assertRaisesRegex(ValueError, "控制时序"),
                ):
                    module.train(cfg)
                constructor.assert_not_called()
                self.assertEqual(
                    list(previous.parent.parent.iterdir()), [previous.parent]
                )

    def test_resume_rejects_legacy_motor_before_creating_environment(self):
        module = _script("train_cyberdog2")
        cfg = module.TrainConfig(env=self.env, agent=self.agent, device="cpu")
        cfg.agent.resume = True
        log_root = self.root / "logs" / "rsl_rl" / cfg.agent.experiment_name
        previous = log_root / "2000-01-01_00-00-00" / "model_10.pt"
        previous.parent.mkdir(parents=True)
        previous.touch()
        dump_yaml(
            previous.parent / "params" / "env.yaml", asdict(cyberdog2_base_env_cfg())
        )
        dump_yaml(previous.parent / "params" / "agent.yaml", asdict(self.agent))
        with (
            patch.object(module, "REPO_ROOT", self.root),
            patch.object(module, "ManagerBasedRlEnv") as constructor,
            self.assertRaisesRegex(ValueError, "续训执行器"),
        ):
            module.train(cfg)
        constructor.assert_not_called()
        self.assertEqual(list(log_root.iterdir()), [previous.parent])


class RunnerResumeTest(unittest.TestCase):
    def make_runner(self, critic_dim=74):
        cfg = asdict(load_rl_cfg("CyberDog2-Flat"))
        cfg["actor"]["hidden_dims"] = (16,)
        cfg["critic"]["hidden_dims"] = (16,)
        cfg["multi_gpu"] = None
        for key in ("actor", "critic"):
            for optional in ("cnn_cfg", "distribution_cfg"):
                if cfg[key].get(optional) is None:
                    cfg[key].pop(optional, None)
        obs = TensorDict(
            {"actor": torch.zeros(2, 47), "critic": torch.zeros(2, critic_dim)},
            batch_size=[2],
        )
        runner = VelocityOnPolicyRunner.__new__(VelocityOnPolicyRunner)
        runner.alg = PPO.construct_algorithm(
            obs, SimpleNamespace(num_envs=2, num_actions=12), cfg, "cpu"
        )
        runner.env = SimpleNamespace(unwrapped=SimpleNamespace(common_step_counter=0))
        runner.current_learning_iteration = 0
        return runner

    def test_flat_actor_initializes_rough_without_loading_critic_or_training_state(
        self,
    ):
        source = self.make_runner()
        target = self.make_runner(critic_dim=261)
        critic_before = {
            name: value.clone()
            for name, value in target.alg.critic.state_dict().items()
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "flat.pt"
            state = source.alg.save()
            for name, value in state["actor_state_dict"].items():
                if "obs_normalizer" in name and value.is_floating_point():
                    value.fill_(0.4)
            state.update(iter=3000, infos={"env_state": {"common_step_counter": 72000}})
            torch.save(state, checkpoint)
            target.load(str(checkpoint), load_cfg={"actor": True}, map_location="cpu")
            for name, value in target.alg.actor.state_dict().items():
                torch.testing.assert_close(value, state["actor_state_dict"][name])
            for name, value in target.alg.critic.state_dict().items():
                torch.testing.assert_close(value, critic_before[name])
            self.assertEqual(target.current_learning_iteration, 0)
            self.assertEqual(target.env.unwrapped.common_step_counter, 0)
            self.assertFalse(target.alg.optimizer.state)

    def test_full_resume_restores_lr_iteration_and_environment_counter(self):
        runner = self.make_runner()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model_10.pt"
            state = runner.alg.save()
            state["optimizer_state_dict"]["param_groups"][0]["lr"] = 0.0004444444
            state.update(iter=10, infos={"env_state": {"common_step_counter": 240}})
            torch.save(state, checkpoint)
            runner.load(str(checkpoint), map_location="cpu")
            self.assertEqual(runner.current_learning_iteration, 11)
            self.assertEqual(runner.env.unwrapped.common_step_counter, 240)
            self.assertEqual(runner.alg.learning_rate, 0.0004444444)
            self.assertEqual(runner.alg.optimizer.param_groups[0]["lr"], 0.0004444444)
            runner.alg.learning_rate = 0.002
            runner.alg.optimizer.param_groups[0]["lr"] = 0.002
            runner.current_learning_iteration = 77
            runner.env.unwrapped.common_step_counter = 123
            runner.load(str(checkpoint), load_cfg={"actor": True}, map_location="cpu")
            self.assertEqual(runner.current_learning_iteration, 77)
            self.assertEqual(runner.env.unwrapped.common_step_counter, 123)
            self.assertEqual(runner.alg.learning_rate, 0.002)
            self.assertEqual(runner.alg.optimizer.param_groups[0]["lr"], 0.002)


if __name__ == "__main__":
    unittest.main()
