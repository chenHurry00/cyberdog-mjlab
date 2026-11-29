"""从检查点旁的 YAML 恢复 Flat 配置，保持当前包中的类型与回调。"""

from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path

import yaml
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.actuator.actuator import ActuatorCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from cyberdog_mjlab.actuators.cyberdog_motor import (
    CyberDogDelayedActuatorCfg,
    CyberDogMotorActuatorCfg,
)


@dataclass(frozen=True)
class _PythonTag:
    name: str
    args: tuple | None = None


class _ConfigLoader(yaml.SafeLoader):
    pass


_ConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node, deep=True)),
)
_ConfigLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/name:",
    lambda loader, name, node: _PythonTag(name),
)
_ConfigLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/object/apply:",
    lambda loader, name, node: _PythonTag(
        name, tuple(loader.construct_sequence(node, deep=True))
    ),
)


def _restore(template, saved, path: str):
    """按现有类型还原数值；结构或回调变更必须显式迁移，不能静默回退。"""
    if (
        path == "env.terminations.patch_boundary"
        and template is None
        and isinstance(saved, dict)
        and saved.get("func")
        == _PythonTag("cyberdog_mjlab.tasks.mdp.terrain.patch_boundary")
    ):
        # 固定难度旧Rough有提前边界重置；只恢复旧YAML，不加回新训练配置。
        from mjlab.managers import TerminationTermCfg

        from cyberdog_mjlab.tasks.mdp.terrain import patch_boundary

        template = TerminationTermCfg(func=patch_boundary, time_out=True)
    if (
        path == "env.scene.entities.robot.collisions[0]"
        and isinstance(saved, dict)
        and isinstance(saved.get("condim"), dict)
    ):
        from cyberdog_mjlab.robot import get_robot_cfg

        template = get_robot_cfg().collisions[0]
    legacy_terms = {
        "env.events.reset_robot_joints": ("events", "reset_robot_joints"),
        "env.events.push_robot": ("events", "push_robot"),
        "env.rewards.joint_acc_l2": ("rewards", "joint_acc_l2"),
    }
    if path in legacy_terms and isinstance(saved, dict):
        from cyberdog_mjlab.tasks.env_cfg import cyberdog2_base_env_cfg

        group, name = legacy_terms[path]
        legacy = getattr(cyberdog2_base_env_cfg(), group)[name]
        if saved.get("func") == _PythonTag(
            f"{legacy.func.__module__}.{legacy.func.__name__}"
        ):
            template = legacy
    if (
        path == "env.events.base_com"
        and isinstance(saved, dict)
        and saved.get("func") == _PythonTag("mjlab.envs.mdp.dr.body.body_com_offset")
    ):
        # 历史 base_com 只平移 COM，新配置在同一项联合采样惯性。
        from cyberdog_mjlab.tasks.env_cfg import cyberdog2_base_env_cfg

        template = cyberdog2_base_env_cfg().events["base_com"]
    if isinstance(template, ActuatorCfg) and isinstance(saved, dict):
        # YAML 的 asdict 不带 dataclass 类名，仅接受项目实际使用的三种结构。
        motor = CyberDogMotorActuatorCfg(
            target_names_expr=(), stiffness=30.0, damping=0.5
        )
        candidates = (
            BuiltinPositionActuatorCfg(
                target_names_expr=(), stiffness=20.0, damping=0.5
            ),
            motor,
            CyberDogDelayedActuatorCfg(base_cfg=motor),
        )
        # 早期 5 ms 显式 PD 诊断配置尚无采样粒度字段，其 lag 就是单物理步。
        wrapper_fields = {f.name for f in fields(candidates[-1])}
        if saved.keys() == wrapper_fields - {"delay_lag_step"}:
            saved = {**saved, "delay_lag_step": 1}
        template = next(
            (
                cfg
                for cfg in candidates
                if saved.keys() == {f.name for f in fields(cfg)}
            ),
            None,
        )
        if template is None:
            raise ValueError(f"{path}: 未知执行器配置，需要显式迁移")
    if isinstance(saved, _PythonTag):
        if (
            callable(template)
            and saved.args is None
            and saved.name == f"{template.__module__}.{template.__name__}"
        ):
            return template
        if isinstance(template, Enum):
            cls = type(template)
            if saved.name == f"{cls.__module__}.{cls.__name__}":
                return cls(*saved.args)
        if isinstance(template, slice) and saved.name == "builtins.slice":
            return slice(*saved.args)
        raise ValueError(f"{path}: Python 类型/回调不兼容：{saved.name}")
    if is_dataclass(template):
        names = {field.name for field in fields(template)}
        if not isinstance(saved, dict) or saved.keys() != names:
            raise ValueError(f"{path}: 配置字段不兼容，需要迁移保存的 YAML")
        result = deepcopy(template)
        for name, value in saved.items():
            setattr(
                result, name, _restore(getattr(template, name), value, f"{path}.{name}")
            )
        if isinstance(result, ActuatorCfg):
            result.__post_init__()
        return result
    if isinstance(template, dict) and isinstance(saved, dict):
        return {
            key: _restore(template.get(key), value, f"{path}.{key}")
            for key, value in saved.items()
        }
    if isinstance(saved, (tuple, list)):
        items = [
            _restore(
                template[i]
                if isinstance(template, (tuple, list)) and i < len(template)
                else None,
                value,
                f"{path}[{i}]",
            )
            for i, value in enumerate(saved)
        ]
        return tuple(items) if isinstance(saved, tuple) else items
    if isinstance(saved, dict):
        # 没有类型模板时不能把 dataclass 的字典误当成可执行配置。
        raise TypeError(f"{path}: 新增配置结构缺少类型模板，需要显式迁移")
    if saved is None or isinstance(saved, (str, bool, int, float)):
        return saved
    raise ValueError(f"{path}: 不支持的配置值 {type(saved).__name__}")


def load_checkpoint_config(
    checkpoint: Path,
    params_dir: Path | None = None,
    task: str = "CyberDog2-Flat",
    randomized: bool = False,
):
    """按训练 YAML 恢复；默认名义回放，randomized 保留训练扰动。"""
    if params_dir is None:
        candidates = (checkpoint.parent / "params", checkpoint.parent.parent / "params")
        params_dir = next((p for p in candidates if (p / "env.yaml").is_file()), None)
    if params_dir is None:
        raise FileNotFoundError(
            "未找到检查点训练配置，请用 --params-dir 指定 params 目录"
        )
    configs = []
    for name, template in (
        ("env", load_env_cfg(task)),
        ("agent", load_rl_cfg(task)),
    ):
        with (params_dir / f"{name}.yaml").open() as stream:
            saved = yaml.load(stream, Loader=_ConfigLoader)
        configs.append(_restore(template, saved, name))
    env, agent = configs
    env.scene.num_envs = 1
    if not randomized:
        env.events = {
            name: term
            for name, term in env.events.items()
            if term.mode == "reset"
            and name not in {"pd_gains", "motor_strength", "encoder_bias"}
        }
        for actuator in env.scene.entities["robot"].articulation.actuators:
            if isinstance(actuator, CyberDogDelayedActuatorCfg):
                actuator.delay_min_lag = actuator.delay_max_lag = 0
        for group in env.observations.values():
            group.enable_corruption = False
    env.commands["twist"].debug_vis = True
    if hasattr(env, "motion"):
        env.motion.preload_transitions = False
    print(f"[INFO] checkpoint params={params_dir.resolve()}", flush=True)
    return env, agent
