"""检查点保存与包含控制接口信息的 ONNX 导出。"""

from pathlib import Path

from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.rl.runner import MjlabOnPolicyRunner

from cyberdog_mjlab.actuators.cyberdog_motor import CyberDogDelayedActuatorCfg
from cyberdog_mjlab.robot import FOOT_MASS, FOOT_RADIUS, JOINT_NAMES


def actuator_metadata(cfg):
    actuator = cfg.scene.entities["robot"].articulation.actuators[0]
    if not isinstance(actuator, CyberDogDelayedActuatorCfg):
        return {"actuator_model": "legacy_builtin_position"}
    motor = actuator.base_cfg
    return {
        # 显式 motor 的 MuJoCo gainprm 是 1，并非软件 PD 增益。
        "joint_stiffness": [motor.stiffness] * len(JOINT_NAMES),
        "joint_damping": [motor.damping] * len(JOINT_NAMES),
        "actuator_model": motor.model_version,
        "nominal_kp": str(motor.stiffness),
        "nominal_kd": str(motor.damping),
        "effort_limit_nm": str(motor.effort_limit),
        "position_error_limit_deg_hip_thigh_calf": str(motor.position_error_limit_deg),
        "action_delay_unit": "physics_step",
        "action_delay_range_steps": str(
            (actuator.delay_min_lag, actuator.delay_max_lag)
        ),
        "physics_dt": str(cfg.sim.mujoco.timestep),
        "action_delay_resample_steps": str(actuator.delay_update_period),
        "action_delay_quantum_steps": str(actuator.delay_lag_step),
    }


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        previous_counter = self.env.unwrapped.common_step_counter
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg is not None and not load_cfg.get("iteration", False):
            self.env.unwrapped.common_step_counter = previous_counter
        if load_cfg is None or load_cfg.get("optimizer", False):
            # PPO 的自适应调度使用独立标量，不能只还原 Adam 的 param_groups。
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        if load_cfg is None or load_cfg.get("iteration", False):
            # 保存的 iter 已经完成更新，续训从下一次开始。
            self.current_learning_iteration += 1
        return infos

    def export_policy_to_onnx(
        self, path: str, filename: str = "policy.onnx", verbose: bool = False
    ) -> None:
        super().export_policy_to_onnx(path, filename, verbose)
        env = self.env.unwrapped
        actor_cfg = env.cfg.observations["actor"]
        metadata = get_base_metadata(env, Path(path).name)
        metadata.update(actuator_metadata(env.cfg))
        metadata.update(
            {
                "robot_name": "cyberdog2",
                "observation_history_layout": "term-major"
                if actor_cfg.flatten_history_dim
                else "frame-major",
                "observation_history_length": str(actor_cfg.history_length),
                "policy_dt": str(env.step_dt),
                "foot_mass_kg": str(FOOT_MASS),
                "foot_radius_m": str(FOOT_RADIUS),
                "model_parameters": "provisional_40g_spherical_feet_4.03kg_trunk_includes_head",
            }
        )
        if "phase" in actor_cfg.terms:
            metadata["phase_period"] = str(actor_cfg.terms["phase"].params["period"])
            metadata["phase_standing_threshold"] = "0.1"
        if "base_height" in env.cfg.rewards:
            metadata["base_height_target_m"] = str(
                env.cfg.rewards["base_height"].params["target_height"]
            )
        attach_metadata_to_onnx(str(Path(path) / filename), metadata)

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        self.export_policy_to_onnx(str(Path(path).parent))
