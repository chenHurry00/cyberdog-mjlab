#!/usr/bin/env python3
"""将 Go2 平地 NPZ 重定向为 CyberDog2 的 50 Hz 动作数据。"""

# ruff: noqa: E402

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MUJOCO_GL", "disable")

import tyro

from cyberdog_mjlab.motion.retarget import retarget_directory


def main(source_dir: Path, source_model: Path, output_dir: Path):
    report = retarget_directory(source_dir, source_model, output_dir)
    if not report["all_passed_kinematic_checks"]:
        raise SystemExit("部分轨迹未通过运动学检查，详见 manifest.json")


if __name__ == "__main__":
    tyro.cli(main)
