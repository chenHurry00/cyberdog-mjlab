"""47 维观测组装，顺序与 ONNX 元数据一致：

base_ang_vel(3) + projected_gravity(3) + command(3) + phase(2)
+ joint_pos(12) + joint_vel(12) + last_action(12)
"""

import math

import numpy as np

from . import config


def projected_gravity(quat: np.ndarray) -> np.ndarray:
    """把世界系重力方向 [0,0,-1] 旋转到 body 系。quat 为 xyzw。"""
    x, y, z, w = quat
    return np.array(
        [
            2.0 * (y * w - x * z),
            -2.0 * (x * w + y * z),
            2.0 * (x * x + y * y) - 1.0,
        ],
        dtype=np.float32,
    )


def gait_phase(elapsed: float, command_norm: float) -> np.ndarray:
    if command_norm < config.PHASE_STAND_THRESHOLD:
        return np.zeros(2, dtype=np.float32)
    t = (elapsed % config.PHASE_PERIOD) / config.PHASE_PERIOD
    return np.array(
        [math.sin(t * 2.0 * math.pi), math.cos(t * 2.0 * math.pi)], dtype=np.float32
    )


def build_obs(
    state,
    command: np.ndarray,
    last_action: np.ndarray,
    elapsed: float,
) -> np.ndarray:
    q_sdk = np.asarray(state.q, dtype=np.float32)
    qd_sdk = np.asarray(state.qd, dtype=np.float32)

    # SDK 顺序 FR/FL/RR/RL -> 训练顺序 FL/FR/RL/RR
    q_train = q_sdk[list(config.TRAIN_TO_SDK)]
    qd_train = qd_sdk[list(config.TRAIN_TO_SDK)]

    joint_pos_rel = q_train - np.asarray(config.DEFAULT_JOINT_POS, dtype=np.float32)
    command = np.asarray(command, dtype=np.float32)
    phase = gait_phase(elapsed, float(np.linalg.norm(command)))

    obs = np.concatenate(
        [
            np.asarray(state.omega, dtype=np.float32),
            projected_gravity(np.asarray(state.quat, dtype=np.float32)),
            command,
            phase,
            joint_pos_rel,
            qd_train,
            np.asarray(last_action, dtype=np.float32),
        ]
    )
    if obs.shape != (config.OBS_DIM,):
        raise ValueError(f"obs 维度错误: {obs.shape}")
    return obs
