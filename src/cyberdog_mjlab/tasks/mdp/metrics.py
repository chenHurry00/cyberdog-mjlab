"""平地机身与执行器指标，独立于训练奖励。"""


def base_height_m(env):
    return env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def motor_diagnostic(env, quantity):
    """每环境的最后物理子步指标，奖励和上一策略动作不受影响。"""
    actuator = env.scene["robot"].actuators[0]
    motor = actuator.base_actuator
    if quantity == "delay_ms":
        return actuator.current_lags.float() * env.cfg.sim.mujoco.timestep * 1000
    values = {
        "position_error_rad": motor.position_error,
        "error_clip_fraction": motor.error_clipped,
        "torque_saturation_fraction": motor.torque_saturated,
        "strength": motor.motor_strength,
    }
    return values[quantity].float().abs().mean(dim=-1)
