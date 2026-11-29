"""从 CyberDog2 Flat 模型与 MDP 构造独立 AMP 平地任务。"""

from dataclasses import dataclass, field, fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from cyberdog_mjlab.tasks.amp.observations import amp_state
from cyberdog_mjlab.tasks.amp.rl.motion_loader import MotionCfg
from cyberdog_mjlab.tasks.env_cfg import cyberdog2_base_env_cfg
from cyberdog_mjlab.tasks.stance_cfg import apply_stance_cfg


@dataclass(kw_only=True)
class AmpEnvCfg(ManagerBasedRlEnvCfg):
    motion: MotionCfg = field(default_factory=MotionCfg)

    @property
    def class_type(self):
        from cyberdog_mjlab.tasks.amp.env import AmpLocoEnv

        return AmpLocoEnv


def cyberdog2_amp_env_cfg(play: bool = False) -> AmpEnvCfg:
    base = cyberdog2_base_env_cfg(play)
    cfg = AmpEnvCfg(
        **{item.name: getattr(base, item.name) for item in fields(base)},
        motion=MotionCfg(preload_transitions=not play),
    )
    for group in ("actor", "critic"):
        cfg.observations[group].terms.pop("phase")
    cfg.observations["amp"] = ObservationGroupCfg(
        terms={"state": ObservationTermCfg(func=amp_state)},
        concatenate_terms=True,
        enable_corruption=False,
    )
    cfg.rewards.pop("foot_gait")
    cfg.rewards.pop("foot_clearance")
    # 参考 AMP 的速度任务预算；不叠加固定步态/抬脚轨迹。
    cfg.rewards["track_linear_velocity"].weight = 5.0
    cfg.rewards["track_angular_velocity"].weight = 2.0
    cfg.commands["twist"].ranges.lin_vel_x = (-0.3, 0.6)
    cfg.commands["twist"].ranges.lin_vel_y = (-0.2, 0.2)
    cfg.commands["twist"].ranges.ang_vel_z = (-0.5, 0.5)
    return cfg


def cyberdog2_amp25_env_cfg(play: bool = False) -> AmpEnvCfg:
    cfg = apply_stance_cfg(cyberdog2_amp_env_cfg(play))
    cfg.motion.motion_dir = "package://assets/motions/cyberdog2_25cm"
    return cfg
