"""键盘 TUI：状态显示与模式切换。"""

import curses
import time
from dataclasses import dataclass

from . import config


@dataclass
class ControlState:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    running: bool = True
    reset_requested: bool = False
    quit_requested: bool = False
    mode_request: str = ""
    mode: str = "damping"
    stand_progress: float = 0.0
    policy_kp: float = config.POLICY_KP
    policy_kd: tuple = config.POLICY_KD


KEY_BINDINGS = {
    ord("w"): ("vx", +0.1),
    ord("s"): ("vx", -0.1),
    ord("a"): ("vy", +0.1),
    ord("d"): ("vy", -0.1),
    ord("q"): ("wz", +0.1),
    ord("e"): ("wz", -0.1),
}

MODE_LABELS = {
    "damping": "阻尼",
    "standing": "站立",
    "policy": "运控",
}


def _draw(stdscr, ctrl: ControlState, state, latency_ms: float, fps: float) -> None:
    stdscr.erase()
    h, w = stdscr.getmaxyx()

    title = " CyberDog 2 部署控制台 "
    stdscr.attron(curses.A_REVERSE)
    stdscr.addstr(0, max(0, (w - len(title)) // 2), title)
    stdscr.attroff(curses.A_REVERSE)

    mode = MODE_LABELS.get(ctrl.mode, ctrl.mode)
    if ctrl.mode == "standing":
        mode = f"站立 {ctrl.stand_progress * 100:3.0f}%"
    err = int(state.err_flag)
    err_text = "正常" if err == 0 else f"0x{err:02x}"
    flags = int(((state.motor_flags & 0x3FFFFFFF) != 0).sum())

    rows = [
        f"模式      {mode}",
        f"指令      vx={ctrl.vx:+.2f}  vy={ctrl.vy:+.2f}  wz={ctrl.wz:+.2f}",
        f"状态      err={err_text}  电机异常={flags}  控制间隔={state.ctrl_interval * 1000:.1f}ms",
        f"姿态      roll={state.rpy[0]:+.2f}  pitch={state.rpy[1]:+.2f}  yaw={state.rpy[2]:+.2f}",
        f"推理      {latency_ms:.2f} ms   刷新 {min(fps, 99):.0f} Hz",
        f"增益      kp={ctrl.policy_kp:.0f}  kd髋/腿/膝="
        f"{ctrl.policy_kd[0]:.2f}/{ctrl.policy_kd[1]:.2f}/{ctrl.policy_kd[2]:.2f}",
    ]
    for i, text in enumerate(rows):
        stdscr.addstr(2 + i, 2, text[: w - 4])

    y = 8
    stdscr.addstr(y, 2, "关节角度（训练顺序）:")
    names = ("FL", "FR", "RL", "RR")
    for leg in range(4):
        base = leg * 3
        line = (
            f"{names[leg]}  hip={state.q[base]:+.2f}  "
            f"thigh={state.q[base + 1]:+.2f}  calf={state.q[base + 2]:+.2f}"
        )
        stdscr.addstr(y + 1 + leg, 2, line[: w - 4])

    help_y = min(h - 5, y + 7)
    stdscr.addstr(help_y, 2, "W/S 前后   A/D 横移   Q/E 转向   0 指令清零   R 重置策略"[: w - 4])
    stdscr.addstr(help_y + 1, 2, "空格 站立   P 运控   X 阻尼   [ ] kp   , . kd±0.2   Esc 退出"[: w - 4])
    stdscr.refresh()


def run_tui(ctrl: ControlState, get_state, get_latency) -> None:
    def _loop(stdscr):
        curses.curs_set(0)
        stdscr.nodelay(True)
        stdscr.keypad(True)
        try:
            curses.start_color()
            curses.use_default_colors()
        except curses.error:
            pass

        last = time.time()
        fps = 0.0
        while ctrl.running and not ctrl.quit_requested:
            ch = stdscr.getch()
            if ch in KEY_BINDINGS:
                axis, delta = KEY_BINDINGS[ch]
                value = getattr(ctrl, axis) + delta
                setattr(ctrl, axis, value)
                ctrl.vx, ctrl.vy, ctrl.wz = config.CommandLimits().clamp(
                    ctrl.vx, ctrl.vy, ctrl.wz
                )
            elif ch == ord("0"):
                ctrl.vx = ctrl.vy = ctrl.wz = 0.0
            elif ch == ord(" "):
                ctrl.mode_request = "stand"
            elif ch in (ord("p"), ord("P")):
                ctrl.mode_request = "policy"
            elif ch in (ord("x"), ord("X")):
                ctrl.mode_request = "damping"
                ctrl.vx = ctrl.vy = ctrl.wz = 0.0
            elif ch == ord("r"):
                ctrl.reset_requested = True
            elif ch in (ord("["), ord("]")):
                step = -5.0 if ch == ord("[") else 5.0
                ctrl.policy_kp = min(100.0, max(5.0, ctrl.policy_kp + step))
            elif ch in (ord(","), ord(".")):
                step = -0.2 if ch == ord(",") else 0.2
                ctrl.policy_kd = tuple(
                    min(5.0, max(0.0, round(kd + step, 2)))
                    for kd in ctrl.policy_kd
                )
            elif ch in (27, ord("z")):
                ctrl.quit_requested = True

            now = time.time()
            dt = now - last
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
            last = now

            _draw(stdscr, ctrl, get_state(), get_latency(), fps)
            time.sleep(0.05)

    curses.wrapper(_loop)
