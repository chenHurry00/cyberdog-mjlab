"""唯一 Flat 的执行器与域随机化；AMP 保持原模型。"""

import math

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.spec_config import CollisionCfg

from cyberdog_mjlab.actuators.cyberdog_motor import (
    CyberDogDelayedActuatorCfg,
    CyberDogMotorActuatorCfg,
)
from cyberdog_mjlab.robot import JOINT_NAMES
from cyberdog_mjlab.tasks.mdp.domain_randomization import (
    motor_strength,
    push_by_episode_step,
    reset_joints_scaled,
)
from cyberdog_mjlab.tasks.mdp.metrics import motor_diagnostic
from cyberdog_mjlab.tasks.mdp.rewards import joint_acc_control_l2


def apply_sim2real_cfg(cfg, play=False):
    # 5 ms 对该低惯量腿部的显式 PD 过粗；保持策略 50 Hz，细化物理积分。
    cfg.sim.mujoco.timestep = 0.001
    cfg.sim.mujoco.integrator = "implicitfast"
    # 与 Go2 MJLab MoE 的默认接触基线一致，避免依赖框架默认值。
    cfg.sim.mujoco.cone = "pyramidal"
    cfg.sim.mujoco.impratio = 1.0
    cfg.sim.mujoco.iterations = 10
    cfg.sim.mujoco.ls_iterations = 20
    cfg.decimation = 20
    # E5 保留默认软接触；所有碰撞体都有摩擦、使用机器人侧系数并开启自碰撞。
    # 显式覆盖 XML 的足端 solimp=.../0.023，避免继续沿用旧速度任务的接触宽度。
    cfg.scene.entities["robot"].collisions = (
        CollisionCfg(
            geom_names_expr=(".*_collision",),
            condim=3,
            priority=1,
            contype=1,
            conaffinity=1,
            friction=(1.0, 0.005, 0.0001),
            solref=(0.02, 1.0),
            solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
        ),
    )
    cfg.rewards["joint_acc_l2"].func = joint_acc_control_l2
    cfg.scene.entities["robot"].articulation.actuators = (
        CyberDogDelayedActuatorCfg(
            base_cfg=CyberDogMotorActuatorCfg(
                target_names_expr=JOINT_NAMES,
                stiffness=30.0,
                damping=0.5,
                effort_limit=12.0,
                armature=0.0,
            ),
            delay_min_lag=0,
            delay_max_lag=0 if play else 20,
            delay_lag_step=5,
            delay_update_period=cfg.decimation,
            delay_per_env_phase=False,
        ),
    )
    if not play:
        cfg.events["foot_friction"].params.update(
            asset_cfg=SceneEntityCfg("robot", geom_names=(".*_collision",)),
            ranges=(0.5, 1.5),
        )
        cfg.events["reset_base"].params["pose_range"].update(
            x=(-1.0, 1.0), y=(-1.0, 1.0)
        )
        cfg.events["reset_base"].params["velocity_range"] = {
            axis: (-0.5, 0.5) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        cfg.events["reset_robot_joints"] = EventTermCfg(
            func=reset_joints_scaled, mode="reset"
        )
        cfg.events["pd_gains"] = EventTermCfg(
            func=dr.pd_gains,
            mode="reset",
            params={"kp_range": (0.9, 1.1), "kd_range": (0.9, 1.1)},
        )
        cfg.events["motor_strength"] = EventTermCfg(func=motor_strength, mode="reset")
        cfg.events["encoder_bias"].mode = "reset"
        cfg.events["encoder_bias"].params["bias_range"] = (-0.035, 0.035)
        # 质量和惯量一起变化，避免只改质量破坏惯性一致性。
        cfg.events["base_com"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)),
                "alpha_range": (
                    0.5 * math.log(3.53 / 4.03),
                    0.5 * math.log(4.53 / 4.03),
                ),
                "t_range": (-0.01, 0.01),
            },
        )
        cfg.events["link_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=(".*_(hip|thigh|calf|foot)",)
                ),
                "alpha_range": (0.5 * math.log(0.9), 0.5 * math.log(1.1)),
            },
        )
        cfg.events["push_robot"] = EventTermCfg(func=push_by_episode_step, mode="step")
    for name in (
        "position_error_rad",
        "error_clip_fraction",
        "torque_saturation_fraction",
        "strength",
        "delay_ms",
    ):
        cfg.metrics[f"motor_{name}"] = MetricsTermCfg(
            func=motor_diagnostic,
            params={"quantity": name},
        )
    return cfg
