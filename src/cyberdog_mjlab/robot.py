"""CyberDog2 模型、关节顺序与位置执行器配置。"""

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

from cyberdog_mjlab import PACKAGE_ROOT

MODEL_PATH = PACKAGE_ROOT / "assets" / "cyberdog2" / "cyberdog2.xml"
LEG_NAMES = ("FL", "FR", "RL", "RR")
JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint" for leg in LEG_NAMES for joint in ("hip", "thigh", "calf")
)
FOOT_GEOM_NAMES = tuple(f"{leg}_foot_collision" for leg in LEG_NAMES)
# 髋部预偏置抵消站立时的外展负载；零髋目标会在该模型上逐渐后倾。
DEFAULT_JOINT_POS = (-0.1, 0.66, -1.17, 0.1, 0.66, -1.17) * 2
INITIAL_HEIGHT = 0.275
EXPECTED_MASS = 7.998
FOOT_RADIUS = 0.019
FOOT_MASS = 0.04


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    assets: dict[str, bytes] = {}
    update_assets(assets, MODEL_PATH.parent / "meshes", spec.meshdir)
    spec.assets = assets
    return spec


def get_robot_cfg() -> EntityCfg:
    # 每次新建配置，防止训练与回放共享可变状态。
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, INITIAL_HEIGHT),
            joint_pos=dict(zip(JOINT_NAMES, DEFAULT_JOINT_POS)),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=JOINT_NAMES,
                    stiffness=20.0,
                    damping=0.5,
                    effort_limit=12.0,
                    armature=0.0,
                ),
            ),
            soft_joint_pos_limit_factor=0.9,
        ),
        collisions=(
            CollisionCfg(
                geom_names_expr=(".*_collision",),
                condim={".*_foot_collision": 3, ".*_collision": 1},
                priority={".*_foot_collision": 1},
                friction={".*_foot_collision": (0.6,)},
                solimp={".*_foot_collision": (0.9, 0.95, 0.023)},
                contype=1,
                conaffinity=0,
            ),
        ),
    )
