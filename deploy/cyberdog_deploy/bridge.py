"""LCM 底层通信：订阅机器人状态，发布 motor_ctrl 指令。

对应 cyberdog_motor_sdk 的 CustomInterface：
  - 状态：spi_data / motor_ctrl_state / state_estimator
  - 指令：motor_ctrl（先乘 MOTOR_SIGNS 转回电机原始坐标）
"""

import threading
import time
from dataclasses import dataclass, field

import lcm
import numpy as np

from . import config
from .lcm_types.leg_control_data_lcmt import leg_control_data_lcmt
from .lcm_types.motor_ctrl_lcmt import motor_ctrl_lcmt
from .lcm_types.motor_ctrl_state_lcmt import motor_ctrl_state_lcmt
from .lcm_types.spi_data_t import spi_data_t
from .lcm_types.state_estimator_lcmt import state_estimator_lcmt


@dataclass
class RobotState:
    q: np.ndarray = field(default_factory=lambda: np.zeros(12))
    qd: np.ndarray = field(default_factory=lambda: np.zeros(12))
    tau: np.ndarray = field(default_factory=lambda: np.zeros(12))
    quat: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    rpy: np.ndarray = field(default_factory=lambda: np.zeros(3))
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acc: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v_body: np.ndarray = field(default_factory=lambda: np.zeros(3))
    motor_flags: np.ndarray = field(default_factory=lambda: np.zeros(12, dtype=np.int32))
    err_flag: int = 0x02
    ctrl_interval: float = 0.0
    last_update: float = 0.0
    q_source: str = "none"

    def copy(self) -> "RobotState":
        return RobotState(
            q=self.q.copy(),
            qd=self.qd.copy(),
            tau=self.tau.copy(),
            quat=self.quat.copy(),
            rpy=self.rpy.copy(),
            omega=self.omega.copy(),
            acc=self.acc.copy(),
            pos=self.pos.copy(),
            v_body=self.v_body.copy(),
            motor_flags=self.motor_flags.copy(),
            err_flag=self.err_flag,
            ctrl_interval=self.ctrl_interval,
            last_update=self.last_update,
            q_source=self.q_source,
        )


class LcmBridge:
    def __init__(self) -> None:
        self._lc = lcm.LCM(config.LCM_URL)
        self._state_lc = lcm.LCM(config.LCM_STATE_URL)
        self._lock = threading.Lock()
        self._state = RobotState()
        self._running = False
        self._threads = []

        self._lc.subscribe(config.CHANNEL_SPI_DATA, self._on_spi)
        self._lc.subscribe(config.CHANNEL_MOTOR_CTRL_STATE, self._on_ctrl_state)
        self._lc.subscribe(config.CHANNEL_LEG_DATA, self._on_leg_data)
        self._state_lc.subscribe(config.CHANNEL_STATE_ESTIMATOR, self._on_estimator)

    def start(self) -> None:
        self._running = True
        for lc in (self._lc, self._state_lc):
            thread = threading.Thread(target=self._loop, args=(lc,), daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._running = False

    def _loop(self, lc: lcm.LCM) -> None:
        while self._running:
            lc.handle_timeout(100)

    def _on_spi(self, channel: str, data: bytes) -> None:
        msg = spi_data_t.decode(data)
        with self._lock:
            state = self._state
            for i in range(4):
                for j, (q_arr, qd_arr, tau_arr) in enumerate(
                    ((msg.q_abad, msg.qd_abad, msg.tau_abad),
                     (msg.q_hip, msg.qd_hip, msg.tau_hip),
                     (msg.q_knee, msg.qd_knee, msg.tau_knee))
                ):
                    idx = i * 3 + j
                    sign = config.MOTOR_SIGNS[idx]
                    state.q[idx] = q_arr[i] * sign
                    state.qd[idx] = qd_arr[i] * sign
                    state.tau[idx] = tau_arr[i] * sign
            state.motor_flags[:] = msg.flags
            state.q_source = "spi"
            state.last_update = time.time()

    def _on_leg_data(self, channel: str, data: bytes) -> None:
        """普通模式下运控只发 leg_control_data；电机模式优先使用 spi_data。"""
        msg = leg_control_data_lcmt.decode(data)
        with self._lock:
            state = self._state
            if state.q_source == "spi":
                return
            for i in range(12):
                sign = config.MOTOR_SIGNS[i]
                state.q[i] = msg.q[i] * sign
                state.qd[i] = msg.qd[i] * sign
                state.tau[i] = msg.tau_est[i] * sign
            state.q_source = "leg"
            state.last_update = time.time()

    def _on_ctrl_state(self, channel: str, data: bytes) -> None:
        msg = motor_ctrl_state_lcmt.decode(data)
        with self._lock:
            self._state.err_flag = msg.err_flag
            self._state.ctrl_interval = msg.ctrl_topic_interval

    def _on_estimator(self, channel: str, data: bytes) -> None:
        msg = state_estimator_lcmt.decode(data)
        with self._lock:
            state = self._state
            # 实机 state_estimator 发布 wxyz，RobotState / obs_builder 使用 xyzw。
            state.quat[:] = (msg.quat[1], msg.quat[2], msg.quat[3], msg.quat[0])
            state.rpy[:] = msg.rpy
            state.omega[:] = msg.omegaBody
            state.acc[:] = msg.aBody
            state.pos[:] = msg.p
            state.v_body[:] = msg.vBody

    def snapshot(self) -> RobotState:
        with self._lock:
            return self._state.copy()

    def send(
        self,
        q_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        qd_des: np.ndarray = None,
        tau_des: np.ndarray = None,
    ) -> None:
        msg = motor_ctrl_lcmt()
        for i in range(12):
            sign = config.MOTOR_SIGNS[i]
            msg.q_des[i] = float(q_des[i] * sign)
            msg.qd_des[i] = float((qd_des[i] if qd_des is not None else 0.0) * sign)
            msg.kp_des[i] = float(kp[i])
            msg.kd_des[i] = float(kd[i])
            msg.tau_des[i] = float((tau_des[i] if tau_des is not None else 0.0) * sign)
        self._lc.publish(config.CHANNEL_MOTOR_CTRL, msg.encode())

    def send_zero(self) -> None:
        zeros = np.zeros(12)
        self.send(zeros, zeros, zeros)

    def send_damping(self) -> None:
        """高阻尼模式：kp=0, kd=config.DAMPING_KD, 目标位置与力矩为零。"""
        zeros = np.zeros(12)
        kd = np.full(12, config.DAMPING_KD, dtype=np.float32)
        self.send(zeros, zeros, kd)
