#!/usr/bin/env python3
"""CyberDog 2 部署入口：50 Hz 策略循环 + 键盘 TUI。

用法（NX 上）：
    python3 scripts/run_deploy.py --engine /SDCARD/deploy/policy.engine
    python3 scripts/run_deploy.py --engine /SDCARD/deploy/policy.engine --dry-run

注意：TensorRT/pycuda 的 CUDA context 与线程绑定，Policy 必须在控制线程内创建。
"""

import argparse
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "deploy"))

from cyberdog_deploy.runner import DeployRunner  # noqa: E402
from cyberdog_deploy.tui import ControlState, run_tui  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="TensorRT engine 路径")
    ap.add_argument("--dry-run", action="store_true", help="不发送 LCM 指令，仅推理")
    args = ap.parse_args()

    ctrl = ControlState()
    holder = {}
    ready = threading.Event()

    def control_loop() -> None:
        runner = None
        try:
            runner = DeployRunner(args.engine, ctrl, dry_run=args.dry_run)
            runner.start()
            holder["runner"] = runner
            ready.set()

            next_t = time.perf_counter()
            while ctrl.running and not ctrl.quit_requested:
                runner.step()
                next_t += 0.02
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()
        except Exception as error:
            holder["error"] = error
        finally:
            try:
                if runner is not None:
                    runner.shutdown()
            except Exception as error:
                holder.setdefault("error", error)
            finally:
                ctrl.running = False
                ready.set()

    thread = threading.Thread(target=control_loop)
    thread.start()

    try:
        ready.wait()
        if "runner" in holder:
            runner = holder["runner"]
            run_tui(ctrl, runner.state_snapshot, runner.latency)
    finally:
        ctrl.running = False
        thread.join()

    if "error" in holder:
        raise RuntimeError("部署控制线程失败") from holder["error"]


if __name__ == "__main__":
    main()
