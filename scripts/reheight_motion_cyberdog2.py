#!/usr/bin/env python3
"""保留足端轨迹，导出指定平均机身高度的独立 CyberDog2 数据集。"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MUJOCO_GL", "disable")

import tyro

from cyberdog_mjlab import PACKAGE_ROOT
from cyberdog_mjlab.motion.reheight import reheight_directory


def main(
    motion_dir: Path = PACKAGE_ROOT / "assets" / "motions" / "cyberdog2",
    output_dir: Path = PACKAGE_ROOT / "assets" / "motions" / "cyberdog2_25cm",
    height: float = 0.25,
):
    report = reheight_directory(motion_dir, output_dir, height)
    if not report["all_passed_kinematic_checks"]:
        raise SystemExit("部分轨迹未通过运动学检查，详见 manifest.json")


if __name__ == "__main__":
    tyro.cli(main)
