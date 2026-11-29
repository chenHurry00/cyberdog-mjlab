"""共享站姿参考、重置高度与高度目标；高度不作为 Flat 任务名。"""

from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from cyberdog_mjlab.robot import JOINT_NAMES
from cyberdog_mjlab.tasks import mdp

TARGET_HEIGHT = 0.25
# 固定原站姿足端 XY、机身水平，通过当前 CyberDog2 模型的限位 IK 求得。
STANDING_JOINT_POS = (
    -0.10944886628112674,
    0.81598027357906,
    -1.4216631112224927,
    0.10944886628112674,
    0.81598027357906,
    -1.4216631112224927,
) * 2


def apply_stance_cfg(cfg):
    """使动作参考、重置高度、奖励和高度指标采用同一 25 cm 目标。"""
    initial = cfg.scene.entities["robot"].init_state
    initial.pos = (0.0, 0.0, TARGET_HEIGHT + 0.004)
    initial.joint_pos = dict(zip(JOINT_NAMES, STANDING_JOINT_POS))
    cfg.rewards["base_height"] = RewardTermCfg(
        func=mdp.base_height_error_l2,
        weight=-0.5,
        params={"target_height": TARGET_HEIGHT, "std": 0.025},
    )
    cfg.metrics["base_height_m"] = MetricsTermCfg(func=mdp.base_height_m)
    return cfg
