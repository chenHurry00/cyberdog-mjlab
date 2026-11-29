"""位置误差保护、显式 PD 和物理子步动作延迟。"""

import math
from dataclasses import dataclass

import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.delayed_actuator import DelayedActuator, DelayedActuatorCfg
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg
from mjlab.utils.buffers import DelayBuffer


@dataclass(kw_only=True)
class CyberDogMotorActuatorCfg(IdealPdActuatorCfg):
    model_version: str = "cyberdog_firmware_pd_v1"
    # 按关节名识别，不能依赖模型中的偶然排列。
    position_error_limit_deg: tuple[float, float, float] = (8.0, 10.0, 12.0)

    def __post_init__(self):
        super().__post_init__()
        if self.model_version != "cyberdog_firmware_pd_v1":
            raise ValueError(f"未知执行器版本：{self.model_version}")
        if (
            len(self.position_error_limit_deg) != 3
            or min(self.position_error_limit_deg) <= 0
        ):
            raise ValueError("位置误差限幅必须为髋/大腿/膝三个正角度")

    def build(self, entity, target_ids, target_names):
        return CyberDogMotorActuator(self, entity, target_ids, target_names)


class CyberDogMotorActuator(IdealPdActuator):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        limits = dict(zip(("hip", "thigh", "calf"), self.cfg.position_error_limit_deg))
        self.position_error_limit = torch.tensor(
            [
                math.radians(limits[name.rsplit("_", 2)[1]])
                for name in self._target_names
            ],
            device=device,
        )
        self.motor_strength = torch.ones_like(self.stiffness)
        self.position_error = torch.zeros_like(self.stiffness)
        self.error_clipped = torch.zeros_like(self.stiffness, dtype=torch.bool)
        self.torque_saturated = torch.zeros_like(self.error_clipped)
        self.applied_position_target = torch.zeros_like(self.stiffness)

    def compute(self, cmd: ActuatorCmd):
        self.applied_position_target.copy_(cmd.position_target)
        self.position_error.copy_(cmd.position_target - cmd.pos)
        self.error_clipped.copy_(self.position_error.abs() > self.position_error_limit)
        error = self.position_error.clamp(
            -self.position_error_limit, self.position_error_limit
        )
        effort = self.motor_strength * (
            self.stiffness * error
            + self.damping * (cmd.velocity_target - cmd.vel)
            + cmd.effort_target
        )
        self.torque_saturated.copy_(effort.abs() >= self.force_limit)
        # 强度变化不能绕过最终硬限幅。
        return self._clip_effort(effort)


@dataclass(kw_only=True)
class CyberDogDelayedActuatorCfg(DelayedActuatorCfg):
    delay_lag_step: int = 1

    def __post_init__(self):
        super().__post_init__()
        if self.delay_target != "position":
            raise ValueError("CyberDog 延迟模型只处理位置目标")
        if self.delay_lag_step < 1 or any(
            lag % self.delay_lag_step
            for lag in (self.delay_min_lag, self.delay_max_lag)
        ):
            raise ValueError("延迟上下界必须是正采样粒度的整数倍")
        if self.delay_hold_prob != 0:
            raise ValueError("CyberDog 延迟按策略周期独立采样，不使用 hold probability")

    def build(self, entity, target_ids, target_names):
        return CyberDogDelayedActuator(
            self, self.base_cfg.build(entity, target_ids, target_names)
        )


class _QuantizedDelayBuffer(DelayBuffer):
    """只改变 lag 的离散采样，历史和 reset 仍由原生缓冲管理。"""

    def __init__(self, lag_step, **kwargs):
        super().__init__(**kwargs)
        self.lag_step = lag_step

    def _sample_lags(self, mask):
        candidates = (
            torch.randint(
                self.min_lag // self.lag_step,
                self.max_lag // self.lag_step + 1,
                (self.batch_size,),
                device=self.device,
                generator=self.generator,
            )
            * self.lag_step
        )
        return torch.where(mask, candidates, self.current_lags)


class CyberDogDelayedActuator(DelayedActuator):
    """复用原生队列，仅修正 reset 后历史不足时的零残差语义。"""

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        if self.cfg.delay_lag_step != 1:
            self._delay_buffers["position"] = _QuantizedDelayBuffer(
                lag_step=self.cfg.delay_lag_step,
                min_lag=self.cfg.delay_min_lag,
                max_lag=self.cfg.delay_max_lag,
                batch_size=data.nworld,
                device=device,
                update_period=self.cfg.delay_update_period,
                per_env_phase=self.cfg.delay_per_env_phase,
            )
        self.history_steps = torch.zeros(data.nworld, dtype=torch.long, device=device)

    @property
    def current_lags(self):
        return self._delay_buffers["position"].current_lags

    def compute(self, cmd: ActuatorCmd):
        buffer = self._delay_buffers["position"]
        buffer.append(cmd.position_target)
        target = buffer.compute()
        data = self.entity.data
        initial = (data.default_joint_pos - data.encoder_bias)[:, self._target_ids]
        target = torch.where(
            (self.history_steps < self.current_lags)[:, None], initial, target
        )
        self.history_steps.add_(1).clamp_(max=self.cfg.delay_max_lag + 1)
        return self.base_actuator.compute(
            ActuatorCmd(
                position_target=target,
                velocity_target=cmd.velocity_target,
                effort_target=cmd.effort_target,
                pos=cmd.pos,
                vel=cmd.vel,
            )
        )

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.history_steps[slice(None) if env_ids is None else env_ids] = 0
