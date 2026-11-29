#!/usr/bin/env python3
"""训练 CyberDog2 Flat；支持配置覆盖、断点续训和 ONNX 导出。"""

# ruff: noqa: E402

import hashlib
import importlib.metadata
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
os.environ.setdefault("MUJOCO_GL", "disable")

import mjlab
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.tasks.checkpoint_config import load_checkpoint_config


@dataclass
class TrainConfig:
    env: ManagerBasedRlEnvCfg
    agent: RslRlOnPolicyRunnerCfg
    device: str = "cuda:0"
    enable_nan_guard: bool = True
    task: str = "CyberDog2-Flat"


def train(cfg: TrainConfig) -> None:
    configure_torch_backends()
    cfg.env.seed = cfg.agent.seed
    cfg.env.sim.nan_guard.enabled = cfg.enable_nan_guard
    log_root = REPO_ROOT / "logs" / "rsl_rl" / cfg.agent.experiment_name
    # 默认 load_run 会选最新目录，必须先解析旧检查点再创建本次目录。
    checkpoint = (
        get_checkpoint_path(log_root, cfg.agent.load_run, cfg.agent.load_checkpoint)
        if cfg.agent.resume
        else None
    )
    if checkpoint is not None:
        saved_env, _ = load_checkpoint_config(
            Path(checkpoint), task=cfg.task, randomized=True
        )
        saved_actuators = saved_env.scene.entities["robot"].articulation.actuators
        current_actuators = cfg.env.scene.entities["robot"].articulation.actuators
        if saved_actuators != current_actuators:
            raise ValueError(
                "续训执行器与保存的 YAML 不一致；请使用原配置续训，新模型需单独训练"
            )
        if (
            saved_env.sim.mujoco.timestep != cfg.env.sim.mujoco.timestep
            or saved_env.decimation != cfg.env.decimation
        ):
            raise ValueError(
                "续训控制时序与保存的 YAML 不一致；请使用原物理步长和策略周期"
            )
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if cfg.agent.run_name:
        run_name += "_" + cfg.agent.run_name
    log_dir = log_root / run_name
    log_dir.mkdir(parents=True, exist_ok=False)
    # 固化实际运行的代码与模型指纹，拷贝工作区也能追溯实验。
    source_paths = sorted((REPO_ROOT / "src" / "cyberdog_mjlab").rglob("*"))
    manifest = {
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "mjlab",
                "mujoco",
                "mujoco-warp",
                "warp-lang",
                "rsl-rl-lib",
                "torch",
            )
        },
        "gpu": torch.cuda.get_device_name(cfg.device)
        if cfg.device.startswith("cuda")
        else "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sha256": {
            str(path.relative_to(REPO_ROOT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in source_paths
            if path.is_file() and "__pycache__" not in path.parts
        },
    }
    (log_dir / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[INFO] device={cfg.device}, seed={cfg.agent.seed}, log_dir={log_dir}",
        flush=True,
    )
    env_cls = getattr(cfg.env, "class_type", ManagerBasedRlEnv)
    env = env_cls(cfg=cfg.env, device=cfg.device)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)
        runner_cls = load_runner_cls(cfg.task)
        runner = runner_cls(wrapped, asdict(cfg.agent), str(log_dir), cfg.device)
        if checkpoint is not None:
            runner.load(str(checkpoint), map_location=cfg.device)
            print(f"[INFO] resume={checkpoint}", flush=True)
        dump_yaml(log_dir / "params" / "env.yaml", asdict(cfg.env))
        dump_yaml(log_dir / "params" / "agent.yaml", asdict(cfg.agent))
        runner.learn(
            num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
        )
    finally:
        env.close()


if __name__ == "__main__":
    train(
        tyro.cli(
            TrainConfig,
            default=TrainConfig(
                env=load_env_cfg("CyberDog2-Flat"), agent=load_rl_cfg("CyberDog2-Flat")
            ),
            config=mjlab.TYRO_FLAGS,
        )
    )
