#!/usr/bin/env python3
"""训练独立 CyberDog2 Rough；复用通用训练与检查点入口。"""

import mjlab
import tyro
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from train_cyberdog2 import TrainConfig, train

if __name__ == "__main__":
    task = "CyberDog2-Rough"
    train(
        tyro.cli(
            TrainConfig,
            default=TrainConfig(
                env=load_env_cfg(task), agent=load_rl_cfg(task), task=task
            ),
            config=mjlab.TYRO_FLAGS,
        )
    )
