#!/usr/bin/env python3
"""离线自检：不连接 LCM，用默认姿态跑一遍 obs -> engine 推理。

用法（NX 上）：
    python3 scripts/selfcheck_deploy.py /SDCARD/deploy/policy2500.engine
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "deploy"))

from cyberdog_deploy import config  # noqa: E402
from cyberdog_deploy.bridge import RobotState  # noqa: E402
from cyberdog_deploy.obs_builder import build_obs  # noqa: E402
from cyberdog_deploy.policy import Policy  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("用法: selfcheck_deploy.py <engine>")

    state = RobotState()
    state.q[:] = config.SDK_DEFAULT_JOINT_POS
    state.quat[:] = (0.0, 0.0, 0.0, 1.0)
    state.err_flag = 0

    obs = build_obs(state, np.zeros(3), np.zeros(12), 0.0)
    policy = Policy(sys.argv[1])
    try:
        action = policy.infer(obs)
    finally:
        policy.close()

    q_des = np.asarray(config.DEFAULT_JOINT_POS) + config.ACTION_SCALE * action
    print(f"obs    {obs.shape}  [{obs.min():+.3f}, {obs.max():+.3f}]")
    print(f"action {action.shape}  [{action.min():+.3f}, {action.max():+.3f}]")
    print(f"q_des  {np.array2string(q_des, precision=3)}")


if __name__ == "__main__":
    main()
