#!/usr/bin/env python3
"""训练独立 CyberDog2 AMP Flat；复用 Flat 的日志、指纹与续训入口。"""

import mjlab
import tyro
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from train_cyberdog2 import TrainConfig, train

if __name__ == "__main__":
    task = "CyberDog2-AMP-Flat"
    train(
        tyro.cli(
            TrainConfig,
            default=TrainConfig(
                env=load_env_cfg(task), agent=load_rl_cfg(task), task=task
            ),
            config=mjlab.TYRO_FLAGS,
        )
    )
