"""50 Hz 部署主循环与模式状态机。

模式循环：DAMPING -> STANDING（软启动）-> POLICY -> DAMPING -> ...
"""

import time

import numpy as np

from . import config
from .bridge import LcmBridge, RobotState
from .obs_builder import build_obs
from .policy import Policy
from .tui import ControlState


class Mode:
    DAMPING = "damping"
    STANDING = "standing"
    POLICY = "policy"


class DeployRunner:
    def __init__(self, engine_path: str, ctrl: ControlState, dry_run: bool = False):
        self.ctrl = ctrl
        self.dry_run = dry_run
        self.bridge = None if dry_run else LcmBridge()
        self.policy = Policy(engine_path)

        self.default_sdk = np.asarray(config.SDK_DEFAULT_JOINT_POS, dtype=np.float32)
        self.last_action = np.zeros(12, dtype=np.float32)
        self.elapsed = 0.0
        self.latency_ms = 0.0
        self._state = None

        self.mode = Mode.DAMPING
        self.stand_t0 = 0.0
        self.q_start = None
        self.stand_progress = 0.0

    def start(self) -> None:
        if self.bridge is not None:
            self.bridge.start()
            self._wait_state()
            self._activate_motor_mode()

    def _wait_state(self, timeout: float = 3.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            state = self.bridge.snapshot()
            if state.last_update > 0:
                return
            time.sleep(0.05)
        raise RuntimeError("等待机器人状态超时（检查 LCM 与运控板连接）")

    def _activate_motor_mode(self, frames: int = 100, timeout: float = 6.0) -> None:
        """持续全零帧，等待运控板确认通信超时已经复位。"""
        deadline = time.monotonic() + timeout
        sent = 0
        while time.monotonic() < deadline:
            self.bridge.send_zero()
            sent += 1
            time.sleep(0.01)
            # 冷启动时固件有重连等待期，固定1秒全零帧可能不足以复位。
            if sent >= frames and not self.bridge.snapshot().err_flag & 0x02:
                return
        raise RuntimeError("电机控制模式激活超时：运控板通信超时未复位")

    def _handle_request(self, state) -> None:
        request = self.ctrl.mode_request
        if not request:
            return
        self.ctrl.mode_request = ""

        if request == "damping":
            self.mode = Mode.DAMPING
            self.stand_progress = 0.0
        elif request == "stand" and self.mode == Mode.DAMPING:
            self.q_start = state.q.copy()
            self.stand_t0 = time.time()
            self.stand_progress = 0.0
            self.mode = Mode.STANDING
        elif (
            request == "policy"
            and self.mode == Mode.STANDING
            and self.stand_progress >= 1.0
        ):
            self.last_action[:] = 0.0
            self.elapsed = 0.0
            self.mode = Mode.POLICY

    def step(self) -> None:
        state = self.bridge.snapshot() if self.bridge else self._dummy_state()
        self._state = state
        self._handle_request(state)

        if self.bridge and not self._state_ok(state):
            self.mode = Mode.DAMPING
            self.stand_progress = 0.0
            self.bridge.send_damping()
            self._publish_mode()
            return

        if self.mode == Mode.DAMPING:
            if self.bridge:
                self.bridge.send_damping()
            self._publish_mode()
            return

        if self.mode == Mode.STANDING:
            self._step_standing()
            self._publish_mode()
            return

        self._step_policy(state)
        self._publish_mode()

    def _publish_mode(self) -> None:
        self.ctrl.mode = self.mode
        self.ctrl.stand_progress = self.stand_progress

    def _step_standing(self) -> None:
        t = min(1.0, (time.time() - self.stand_t0) / config.STAND_DURATION)
        self.stand_progress = t
        q_des = (1.0 - t) * self.q_start + t * self.default_sdk
        if self.bridge:
            kp = np.full(12, config.STAND_KP, dtype=np.float32)
            kd = np.full(12, config.STAND_KD, dtype=np.float32)
            self.bridge.send(q_des, kp, kd)

    def _step_policy(self, state) -> None:
        command = np.array([self.ctrl.vx, self.ctrl.vy, self.ctrl.wz], dtype=np.float32)
        obs = build_obs(state, command, self.last_action, self.elapsed)

        t0 = time.perf_counter()
        action = self.policy.infer(obs)
        self.latency_ms = (time.perf_counter() - t0) * 1e3

        if not np.isfinite(action).all():
            # 推理输出异常时不下发，立即回到阻尼模式。
            self.mode = Mode.DAMPING
            self.stand_progress = 0.0
            if self.bridge:
                self.bridge.send_damping()
            return

        if self.ctrl.reset_requested:
            self.last_action[:] = 0.0
            self.elapsed = 0.0
            self.ctrl.reset_requested = False
            return

        self.last_action[:] = action
        q_train = (
            np.asarray(config.DEFAULT_JOINT_POS, dtype=np.float32)
            + config.ACTION_SCALE * action
        )
        q_sdk = q_train[list(config.TRAIN_TO_SDK)]

        if self.bridge:
            kp = np.full(12, self.ctrl.policy_kp, dtype=np.float32)
            kd = np.asarray(self.ctrl.policy_kd, dtype=np.float32)[
                list(config.TRAIN_TO_SDK)
            ]
            self.bridge.send(q_sdk, kp, kd)
        self.elapsed += config.POLICY_DT

    def _state_ok(self, state) -> bool:
        # 只拒绝通信超时（BIT1）；BIT0 为发送间隔警告，BIT2-4 为跳变钳位警告
        if state.err_flag & 0x02:
            return False
        # motor_flags 的 bit30/31 是状态标志，低 30 位才是错误码
        if (state.motor_flags & 0x3FFFFFFF).any():
            return False
        if time.time() - state.last_update > 0.2:
            return False
        return True

    def _dummy_state(self) -> RobotState:
        state = RobotState()
        state.q[:] = self.default_sdk
        state.err_flag = 0
        state.last_update = time.time()
        return state

    def shutdown(self) -> None:
        try:
            if self.bridge:
                try:
                    for _ in range(3):
                        self.bridge.send_damping()
                        time.sleep(0.02)
                finally:
                    self.bridge.stop()
        finally:
            self.policy.close()

    def state_snapshot(self) -> RobotState:
        return self._state if self._state is not None else self._dummy_state()

    def latency(self) -> float:
        return self.latency_ms

    def mode_name(self) -> str:
        return self.mode

    def progress(self) -> float:
        return self.stand_progress
