#!/usr/bin/env python3
"""浏览器播放重定向后的 NPZ，或离屏录制指定轨迹。"""

# ruff: noqa: E402

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import tyro

from cyberdog_mjlab import PACKAGE_ROOT
from cyberdog_mjlab.motion.playback import play_browser, render_video


def main(
    motion_dir: Path = PACKAGE_ROOT / "assets" / "motions" / "cyberdog2",
    port: int = 8081,
    video_file: Path | None = None,
    clips: tuple[str, ...] = (
        "cyberdog2_forward",
        "cyberdog2_left",
        "cyberdog2_turn_left",
    ),
):
    if video_file is not None:
        render_video([motion_dir / f"{name}.npz" for name in clips], video_file)
    else:
        play_browser(motion_dir, port)


if __name__ == "__main__":
    tyro.cli(main)
