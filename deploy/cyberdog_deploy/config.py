"""部署配置：关节映射、观测布局、安全限幅。

关节顺序差异是本文件存在的主要原因：
  训练侧（ONNX 元数据）: FL, FR, RL, RR
  SDK 底层（motor_ctrl）: FR, FL, RR, RL
两者不能直接对应，所有跨边界的数据都必须经过 TRAIN_TO_SDK / SDK_TO_TRAIN 映射。
"""

from dataclasses import dataclass

TRAIN_JOINT_NAMES = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)

SDK_JOINT_NAMES = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)

# 训练索引 -> SDK 索引：(3,4,5, 0,1,2, 9,10,11, 6,7,8)
TRAIN_TO_SDK = tuple(SDK_JOINT_NAMES.index(n) for n in TRAIN_JOINT_NAMES)
SDK_TO_TRAIN = tuple(TRAIN_JOINT_NAMES.index(n) for n in SDK_JOINT_NAMES)

# SDK 用户坐标与电机原始坐标的符号，对应 custom_interface.cpp 中的 sig。
# 订阅 spi_data 后先乘 SIGNS 得到用户坐标，发送 motor_ctrl 前再乘一次。
MOTOR_SIGNS = (1.0, -1.0, -1.0) * 4

# Rough 1 ms model_2000（rough_curriculum_20261128_153746）的训练默认关节角，按保存的 env.yaml 精度对齐。
# 顺序与 TRAIN_JOINT_NAMES 一致。
DEFAULT_JOINT_POS = (
    -0.10944886628112674,
    0.81598027357906,
    -1.4216631112224927,
    0.10944886628112674,
    0.81598027357906,
    -1.4216631112224927,
    -0.10944886628112674,
    0.81598027357906,
    -1.4216631112224927,
    0.10944886628112674,
    0.81598027357906,
    -1.4216631112224927,
)

ACTION_SCALE = 0.25
POLICY_DT = 0.02

# SDK 顺序的默认关节角（state.q 使用该顺序）
SDK_DEFAULT_JOINT_POS = tuple(DEFAULT_JOINT_POS[i] for i in TRAIN_TO_SDK)
PHASE_PERIOD = 0.6
PHASE_STAND_THRESHOLD = 0.1

OBS_DIM = 47
ACTION_DIM = 12

# 部署状态机的增益与时长
STAND_KP = 60.0
STAND_KD = 2.0
POLICY_KP = 30.0
# 训练顺序；每条腿依次为髋、大腿、小腿。Rough 1 ms 训练为统一 kd=0.5。
POLICY_KD = (0.5,) * 12
DAMPING_KD = 1.0
STAND_DURATION = 2.0

# 观测分段，便于调试时定位
OBS_SLICES = {
    "base_ang_vel": slice(0, 3),
    "projected_gravity": slice(3, 6),
    "command": slice(6, 9),
    "phase": slice(9, 11),
    "joint_pos": slice(11, 23),
    "joint_vel": slice(23, 35),
    "last_action": slice(35, 47),
}

LCM_URL = "udpm://239.255.76.67:7667?ttl=255"
LCM_STATE_URL = "udpm://239.255.76.67:7669?ttl=255"

CHANNEL_MOTOR_CTRL = "motor_ctrl"
CHANNEL_MOTOR_CTRL_STATE = "motor_ctrl_state"
CHANNEL_SPI_DATA = "spi_data"
CHANNEL_STATE_ESTIMATOR = "state_estimator"
CHANNEL_LEG_DATA = "leg_control_data"


@dataclass
class CommandLimits:
    """速度指令限幅，保持在训练分布内。"""

    vx: float = 0.6
    vy: float = 0.3
    wz: float = 0.5

    def clamp(self, vx: float, vy: float, wz: float) -> tuple:
        return (
            max(-self.vx, min(self.vx, vx)),
            max(-self.vy, min(self.vy, vy)),
            max(-self.wz, min(self.wz, wz)),
        )
