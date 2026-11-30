"""参考 Go2 velocity 任务的 CyberDog2 平地盲走配置。"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from cyberdog_mjlab.robot import FOOT_GEOM_NAMES, LEG_NAMES, get_robot_cfg
from cyberdog_mjlab.tasks import mdp
from cyberdog_mjlab.tasks.sim2real_cfg import apply_sim2real_cfg
from cyberdog_mjlab.tasks.stance_cfg import apply_stance_cfg

GAIT_PERIOD = 0.6


def cyberdog2_base_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """构造共享 MDP；保留 AMP 原有站姿，由具体任务选择参考姿态。"""
    feet = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="geom", pattern=FOOT_GEOM_NAMES, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    nonfeet = ContactSensorCfg(
        name="nonfoot_ground_touch",
        primary=ContactMatch(
            mode="geom", pattern=".*_collision", entity="robot", exclude=FOOT_GEOM_NAMES
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    # 与模型、接触传感器采用同一个 FL、FR、RL、RR 顺序。
    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
        ),
        "command": ObservationTermCfg(
            func=mdp.generated_commands, params={"command_name": "twist"}
        ),
        "phase": ObservationTermCfg(
            func=mdp.phase, params={"period": GAIT_PERIOD, "command_name": "twist"}
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5)
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }
    critic_terms = {
        **actor_terms,
        "base_lin_vel": ObservationTermCfg(
            func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
        ),
        "foot_height": ObservationTermCfg(
            func=mdp.foot_height,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", site_names=LEG_NAMES, preserve_order=True
                )
            },
        ),
        "foot_air_time": ObservationTermCfg(
            func=mdp.foot_air_time, params={"sensor_name": feet.name}
        ),
        "foot_contact": ObservationTermCfg(
            func=mdp.foot_contact, params={"sensor_name": feet.name}
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=mdp.foot_contact_forces, params={"sensor_name": feet.name}
        ),
    }
    events = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.5, 0.5),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {},
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
        ),
        "foot_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_NAMES),
                "operation": "abs",
                "ranges": (0.3, 1.6),
                "shared_random": True,
            },
        ),
        "encoder_bias": EventTermCfg(
            func=dr.encoder_bias,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "bias_range": (-0.015, 0.015),
            },
        ),
        "base_com": EventTermCfg(
            func=dr.body_com_offset,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)),
                "operation": "add",
                "ranges": {0: (-0.01, 0.01), 1: (-0.01, 0.01), 2: (-0.01, 0.01)},
            },
        ),
        "push_robot": EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 6.0),
            params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
        ),
    }
    rewards = {
        "track_linear_velocity": RewardTermCfg(
            func=mdp.track_linear_velocity,
            weight=2.0,
            params={"command_name": "twist", "std": 0.5},
        ),
        "track_angular_velocity": RewardTermCfg(
            func=mdp.track_angular_velocity,
            weight=1.0,
            params={"command_name": "twist", "std": math.sqrt(0.5)},
        ),
        "body_orientation_l2": RewardTermCfg(
            func=mdp.body_orientation_l2,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk",))},
        ),
        "pose": RewardTermCfg(
            func=mdp.variable_posture,
            weight=1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "command_name": "twist",
                "std_standing": {
                    ".*hip_joint": 0.05,
                    ".*thigh_joint": 0.1,
                    ".*calf_joint": 0.15,
                },
                "std_walking": {
                    ".*hip_joint": 0.15,
                    ".*thigh_joint": 0.35,
                    ".*calf_joint": 0.5,
                },
                "std_running": {
                    ".*hip_joint": 0.15,
                    ".*thigh_joint": 0.35,
                    ".*calf_joint": 0.5,
                },
                "walking_threshold": 0.1,
                "running_threshold": 1.5,
            },
        ),
        "body_ang_vel": RewardTermCfg(
            func=mdp.body_angular_velocity_penalty,
            weight=-0.05,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk",))},
        ),
        "angular_momentum": RewardTermCfg(
            func=mdp.angular_momentum_penalty,
            weight=-0.025,
            params={"sensor_name": "robot/root_angmom"},
        ),
        "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
        "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
        "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
        "foot_gait": RewardTermCfg(
            func=mdp.feet_gait,
            weight=0.5,
            params={
                "period": GAIT_PERIOD,
                "offset": [0.0, 0.5, 0.5, 0.0],
                "threshold": 0.56,
                "command_threshold": 0.1,
                "command_name": "twist",
                "sensor_name": feet.name,
            },
        ),
        "foot_clearance": RewardTermCfg(
            func=mdp.feet_clearance,
            weight=-1.0,
            params={
                "target_height": 0.06,
                "command_name": "twist",
                "command_threshold": 0.1,
                "asset_cfg": SceneEntityCfg(
                    "robot", site_names=LEG_NAMES, preserve_order=True
                ),
            },
        ),
        "foot_slip": RewardTermCfg(
            func=mdp.feet_slip,
            weight=-0.25,
            params={
                "sensor_name": feet.name,
                "command_name": "twist",
                "command_threshold": 0.1,
                "asset_cfg": SceneEntityCfg(
                    "robot", site_names=LEG_NAMES, preserve_order=True
                ),
            },
        ),
        "soft_landing": RewardTermCfg(
            func=mdp.soft_landing,
            weight=-1e-3,
            params={
                "sensor_name": feet.name,
                "command_name": "twist",
                "command_threshold": 0.1,
            },
        ),
        "stand_still": RewardTermCfg(
            func=mdp.stand_still,
            weight=-1.0,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            },
        ),
    }
    if play:
        # 回放保持动力学参数固定，防止重放时重新采样扰动。
        events = {name: cfg for name, cfg in events.items() if cfg.mode == "reset"}
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={"robot": get_robot_cfg()},
            terrain=TerrainEntityCfg(terrain_type="plane"),
            sensors=(feet, nonfeet),
            num_envs=1 if play else 4096,
            extent=2.0,
        ),
        observations={
            "actor": ObservationGroupCfg(
                terms=actor_terms,
                concatenate_terms=True,
                enable_corruption=not play,
                history_length=1,
            ),
            "critic": ObservationGroupCfg(
                terms=critic_terms,
                concatenate_terms=True,
                enable_corruption=False,
                history_length=1,
            ),
        },
        actions={
            "joint_pos": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=(".*",),
                scale=0.25,
                use_default_offset=True,
            )
        },
        commands={
            "twist": UniformVelocityCommandCfg(
                entity_name="robot",
                resampling_time_range=(3.0, 8.0),
                rel_standing_envs=0.1,
                heading_command=False,
                debug_vis=play,
                ranges=UniformVelocityCommandCfg.Ranges(
                    lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.5, 0.5)
                ),
            )
        },
        events=events,
        rewards=rewards,
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "fell_over": TerminationTermCfg(
                func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
            ),
            "illegal_contact": TerminationTermCfg(
                func=mdp.illegal_contact,
                params={"sensor_name": nonfeet.name, "force_threshold": 10.0},
            ),
        },
        metrics={"mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc)},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="trunk",
            distance=1.5,
            elevation=-10.0,
        ),
        sim=SimulationCfg(
            njmax=300,
            nconmax=None,
            contact_sensor_maxmatch=64,
            mujoco=MujocoCfg(
                timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=50
            ),
        ),
        decimation=4,
        episode_length_s=20.0,
    )


def cyberdog2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """唯一 Flat 任务，使用当前站姿和显式高度目标。"""
    return apply_sim2real_cfg(apply_stance_cfg(cyberdog2_base_env_cfg(play)), play)
