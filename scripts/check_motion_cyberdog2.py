#!/usr/bin/env python3
"""独立核验已导出数据的哈希、FK、速度、限位和足接触，不重新运行 IK。"""

# ruff: noqa: E402

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco
import numpy as np
import tyro

from cyberdog_mjlab import PACKAGE_ROOT
from cyberdog_mjlab.motion.retarget import BODY_NAMES, FPS
from cyberdog_mjlab.robot import FOOT_RADIUS, JOINT_NAMES, MODEL_PATH, get_spec


def main(
    motion_dir: Path = PACKAGE_ROOT / "assets" / "motions" / "cyberdog2",
    output: Path | None = None,
):
    manifest = json.loads((motion_dir / "manifest.json").read_text())
    if (
        hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        != manifest["target_model_sha256"]
    ):
        raise ValueError("目标模型已变化，必须重新检查并生成数据")
    model = get_spec().compile()
    data = mujoco.MjData(model)
    bodies = [model.body(name).id for name in BODY_NAMES]
    sites = [model.site(leg).id for leg in ("FL", "FR", "RL", "RR")]
    limits = np.asarray([model.joint(name).range for name in JOINT_NAMES])
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    rotation_matrix = np.empty(9)
    reports = {}
    for name, provenance in manifest["clips"].items():
        path = motion_dir / f"{name}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != provenance["output_sha256"]:
            raise ValueError(f"{name}: SHA256 不匹配")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if (
            tuple(arrays["body_names"]) != BODY_NAMES
            or tuple(arrays["joint_names"]) != JOINT_NAMES
        ):
            raise ValueError(f"{name}: 骨架顺序不匹配")
        if arrays["fps"].item() != FPS:
            raise ValueError(f"{name}: 帧率不匹配")
        count = len(arrays["joint_pos"])
        for key in (
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
        ):
            shape = (
                (count, 12)
                if key.startswith("joint_")
                else (count, 13, 4 if key == "body_quat_w" else 3)
            )
            if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
                raise ValueError(f"{name}: {key} 形状/数值无效")
        position_error, orientation_error, feet = [], [], []
        kinematic_velocity_error = 0.0
        for frame in range(count):
            data.qpos[:3] = arrays["body_pos_w"][frame, 0]
            data.qpos[3:7] = arrays["body_quat_w"][frame, 0]
            data.qpos[7:] = arrays["joint_pos"][frame]
            data.qvel[:3] = arrays["body_lin_vel_w"][frame, 0]
            mujoco.mju_quat2Mat(rotation_matrix, data.qpos[3:7])
            data.qvel[3:6] = (
                rotation_matrix.reshape(3, 3).T @ arrays["body_ang_vel_w"][frame, 0]
            )
            data.qvel[6:] = arrays["joint_vel"][frame]
            mujoco.mj_fwdPosition(model, data)
            position_error.append(
                np.linalg.norm(
                    data.xpos[bodies] - arrays["body_pos_w"][frame], axis=-1
                ).max()
            )
            orientation_error.append(
                (
                    1
                    - np.abs(
                        np.sum(
                            data.xquat[bodies] * arrays["body_quat_w"][frame], axis=-1
                        )
                    )
                ).max()
            )
            feet.append(data.site_xpos[sites].copy())
            for index, body in enumerate(bodies):
                mujoco.mj_jacBody(model, data, jacp, jacr, body)
                kinematic_velocity_error = max(
                    kinematic_velocity_error,
                    float(
                        np.abs(
                            jacp @ data.qvel - arrays["body_lin_vel_w"][frame, index]
                        ).max()
                    ),
                    float(
                        np.abs(
                            jacr @ data.qvel - arrays["body_ang_vel_w"][frame, index]
                        ).max()
                    ),
                )
        feet = np.asarray(feet)
        velocity_error = max(
            float(
                np.abs(
                    np.gradient(
                        arrays[key].astype(float), 1 / FPS, axis=0, edge_order=2
                    )
                    - arrays[target]
                ).max()
            )
            for key, target in (
                ("joint_pos", "joint_vel"),
                ("body_pos_w", "body_lin_vel_w"),
            )
        )
        q = arrays["joint_pos"]
        margin = float(np.minimum(q - limits[:, 0], limits[:, 1] - q).min())
        contact = arrays["contact"].astype(bool)
        interior = contact.copy()
        interior[1:] &= contact[:-1]
        interior[:-1] &= contact[1:]
        slip = np.linalg.norm(np.gradient(feet, 1 / FPS, axis=0)[..., :2], axis=-1)
        result = {
            "frames": count,
            "fk_position_max_m": float(max(position_error)),
            "fk_orientation_1_minus_abs_dot_max": float(max(orientation_error)),
            "finite_difference_velocity_max_error": velocity_error,
            "kinematic_velocity_max_error": kinematic_velocity_error,
            "joint_limit_margin_min_rad": margin,
            "foot_bottom_min_m": float(feet[..., 2].min() - FOOT_RADIUS),
            "contact_slip_p95_m_s": float(np.quantile(slip[interior], 0.95)),
            "root_height_mean_m": float(arrays["body_pos_w"][:, 0, 2].mean()),
            "root_height_range_m": [
                float(arrays["body_pos_w"][:, 0, 2].min()),
                float(arrays["body_pos_w"][:, 0, 2].max()),
            ],
        }
        result["passed"] = bool(
            max(position_error) < 1e-6
            and max(orientation_error) < 1e-6
            and kinematic_velocity_error < 1e-5
            and margin > 0.005
            and result["foot_bottom_min_m"] > -0.002
            and result["contact_slip_p95_m_s"] < 0.1
        )
        if "root_height_mean_target_m" in manifest:
            result["root_height_mean_error_m"] = abs(
                result["root_height_mean_m"] - manifest["root_height_mean_target_m"]
            )
            result["passed"] &= result["root_height_mean_error_m"] < 1e-6
        reports[name] = result
    report = {
        "clips": reports,
        "passed": all(row["passed"] for row in reports.values()),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
    print(text)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    tyro.cli(main)
