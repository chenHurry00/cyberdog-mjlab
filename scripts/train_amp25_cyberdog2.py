#!/usr/bin/env python3
"""使用 25 cm 专家数据、姿态参考和高度目标训练独立 AMP。"""

import mjlab
import tyro
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from train_cyberdog2 import TrainConfig, train

if __name__ == "__main__":
    task = "CyberDog2-AMP-Flat-25cm"
    train(
        tyro.cli(
            TrainConfig,
            default=TrainConfig(
                env=load_env_cfg(task), agent=load_rl_cfg(task), task=task
            ),
            config=mjlab.TYRO_FLAGS,
        )
    )
