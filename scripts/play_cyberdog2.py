#!/usr/bin/env python3
"""通过 MJLab 查看器回放检查点，或无界面验证策略推理。"""

import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_runner_cls
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

import cyberdog_mjlab.tasks  # noqa: F401
from cyberdog_mjlab.tasks.checkpoint_config import load_checkpoint_config


class FixedCommandViserViewer(ViserPlayViewer):
    def setup(self) -> None:
        term = self.env.unwrapped.command_manager.get_term("twist")
        ranges = term.cfg.ranges
        gui_ranges = deepcopy(ranges)
        # MJLab 的 Max 滑条要求正上界；固定的零/负指令不能直接用于 GUI。
        for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
            maximum = max(0.1, *(abs(value) for value in getattr(ranges, axis)))
            setattr(gui_ranges, axis, (-maximum, maximum))
        term.cfg.ranges = gui_ranges
        try:
            super().setup()
        finally:
            term.cfg.ranges = ranges


def play(
    checkpoint_file: Path,
    device: str = "cuda:0",
    viewer: Literal["native", "viser"] = "native",
    command: tuple[float, float, float] = (0.3, 0.0, 0.0),
    headless_steps: int = 0,
    video_file: Path | None = None,
    params_dir: Path | None = None,
    task: str = "CyberDog2-Flat",
    randomized: bool = False,
) -> None:
    if video_file is not None and headless_steps <= 0:
        raise ValueError("录制视频时请同时指定 --headless-steps。")
    cfg, agent = load_checkpoint_config(checkpoint_file, params_dir, task, randomized)
    if video_file is not None:
        # 录制采用固定朝向的侧视角，便于观察步态。
        cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)
        cfg.viewer.elevation = -20.0
    cmd = cfg.commands["twist"]
    cmd.rel_standing_envs = 1.0 if command == (0.0, 0.0, 0.0) else 0.0
    cmd.resampling_time_range = (1e9, 1e9)
    cmd.ranges.lin_vel_x = (command[0], command[0])
    cmd.ranges.lin_vel_y = (command[1], command[1])
    cmd.ranges.ang_vel_z = (command[2], command[2])
    env_cls = getattr(cfg, "class_type", ManagerBasedRlEnv)
    env = env_cls(
        cfg=cfg, device=device, render_mode="rgb_array" if video_file else None
    )
    writer = None
    try:
        if video_file is not None:
            env.sim.mj_model.vis.headlight.ambient[:] = 0.5
            env.sim.mj_model.vis.headlight.diffuse[:] = 0.8
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner_cls = load_runner_cls(task)
        runner = runner_cls(wrapped, asdict(agent), device=device)
        runner.load(str(checkpoint_file), load_cfg={"actor": True}, map_location=device)
        policy = runner.get_inference_policy(device=device)
        if headless_steps:
            if video_file is not None:
                import imageio.v2 as imageio

                video_file.parent.mkdir(parents=True, exist_ok=True)
                writer = imageio.get_writer(str(video_file), fps=round(1 / env.step_dt))
            obs = wrapped.get_observations()
            with torch.inference_mode():
                for _ in range(headless_steps):
                    obs, _, _, _ = wrapped.step(policy(obs))
                    if writer is not None:
                        writer.append_data(env.render())
            print(f"完成 {headless_steps} 步无界面回放。")
        else:
            viewer_cls = (
                NativeMujocoViewer if viewer == "native" else FixedCommandViserViewer
            )
            viewer_cls(wrapped, policy).run()
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == "__main__":
    tyro.cli(play)
