"""Go2 足端轨迹到 CyberDog2 的限位 IK，不依赖参考仓库的 Python 包。"""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import binary_closing, binary_opening
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from cyberdog_mjlab.robot import (
    DEFAULT_JOINT_POS,
    FOOT_RADIUS,
    JOINT_NAMES,
    LEG_NAMES,
    MODEL_PATH,
    get_spec,
)

BODY_NAMES = ("trunk",) + tuple(
    f"{leg}_{body}" for leg in LEG_NAMES for body in ("hip", "thigh", "calf")
)
FPS = 50.0


def sample_source(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按真实时间线性插值关节/位置，对根四元数作最短弧 SLERP。"""
    with np.load(path, allow_pickle=False) as source:
        fps = float(source["fps"].item())
        joints = source["joint_pos"].astype(float)
        root = source["body_pos_w"][:, 0].astype(float)
        quat = source["body_quat_w"][:, 0].astype(float)
    if len(joints) < 3 or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: 无效源帧数或采样率")
    if not all(np.isfinite(x).all() for x in (joints, root, quat)):
        raise ValueError(f"{path}: 源动作含非有限值")
    old_time = np.arange(len(joints)) / fps
    time = np.arange(int(np.floor(old_time[-1] * FPS + 1e-6)) + 1) / FPS
    joints = np.column_stack([np.interp(time, old_time, col) for col in joints.T])
    root = np.column_stack([np.interp(time, old_time, col) for col in root.T])
    rotations = Slerp(old_time, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))(time)
    # 平移并消除起始 yaw，保留轨迹自身的转向和滚转/俯仰。
    yaw = rotations[0].as_euler("xyz")[2]
    inverse_heading = Rotation.from_euler("z", -yaw)
    root[:, :2] -= root[0, :2].copy()
    root = inverse_heading.apply(root)
    rotations = inverse_heading * rotations
    return joints, root, rotations.as_quat()[:, [3, 0, 1, 2]]


def forward_feet(model, joints, roots, quaternions):
    data = mujoco.MjData(model)
    sites = [model.site(leg).id for leg in LEG_NAMES]
    indices = [model.joint(name).qposadr[0] for name in JOINT_NAMES]
    feet = []
    for q, root, quat in zip(joints, roots, quaternions):
        data.qpos[:3], data.qpos[3:7] = root, quat
        data.qpos[indices] = q
        mujoco.mj_fwdPosition(model, data)
        feet.append(data.site_xpos[sites].copy())
    return np.asarray(feet)


def contact_targets(feet: np.ndarray, source_feet: np.ndarray, scale: float):
    """按相对足高推定支撑段；固定落足点，摆动 XY 用零端速 Hermite 连接。"""
    targets = feet.copy()
    floor = np.quantile(source_feet[..., 2], 0.10, axis=0)
    height = np.maximum(source_feet[..., 2] - floor, 0)
    contact = height < 0.006
    # 去掉单帧切换，并填补单帧检测空洞，避免瞬时锁足。
    for leg in range(4):
        padded = np.pad(contact[:, leg], 2, mode="edge")
        contact[:, leg] = binary_opening(
            binary_closing(padded, iterations=1), iterations=1
        )[2:-2]
        edges = np.diff(np.r_[False, contact[:, leg], False].astype(int))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
        anchors = []
        for start, end in zip(starts, ends):
            anchor = targets[start : end + 1, leg, :2].mean(axis=0)
            targets[start : end + 1, leg, :2] = anchor
            anchors.append(anchor)
        for index in range(len(starts) - 1):
            first, last = ends[index], starts[index + 1]
            spline = CubicHermiteSpline(
                [first, last], [anchors[index], anchors[index + 1]], np.zeros((2, 2))
            )
            targets[first : last + 1, leg, :2] = spline(np.arange(first, last + 1))
    targets[..., 2] = FOOT_RADIUS + height * scale
    targets[..., 2][contact] = FOOT_RADIUS
    return targets, contact


def build_model():
    spec = get_spec()
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        contype=1,
        conaffinity=1,
    )
    return spec.compile()


def solve_trajectory(
    model,
    root,
    quat,
    targets,
    source_joints,
    *,
    fixed_root_height=False,
    reference_posture=None,
):
    """足端 IK；可固定给定根高度，姿态与连续性作弱正则。"""
    data = mujoco.MjData(model)
    sites = [model.site(leg).id for leg in LEG_NAMES]
    joint_ids = [model.joint(name).id for name in JOINT_NAMES]
    addresses = model.jnt_qposadr[joint_ids]
    dofs = model.jnt_dofadr[joint_ids]
    limits = model.jnt_range[joint_ids]
    lower = limits[:, 0] + 0.01
    upper = limits[:, 1] - 0.01
    if not fixed_root_height:
        lower, upper = np.r_[0.13, lower], np.r_[0.36, upper]
    result = []
    reference = np.asarray(
        DEFAULT_JOINT_POS if reference_posture is None else reference_posture
    )
    previous = reference.copy()
    source_mean = source_joints.mean(axis=0)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for index in range(len(root)):
        data.qpos[:3], data.qpos[3:7] = root[index], quat[index]
        desired_height = root[index, 2]
        # 源关节角只提供步态变化先验，不能替代足端 IK。
        posture = reference + source_joints[index] - source_mean

        def unpack(x):
            return (desired_height, x) if fixed_root_height else (x[0], x[1:])

        def forward(x):
            data.qpos[2], data.qpos[addresses] = unpack(x)
            mujoco.mj_fwdPosition(model, data)

        def residual(x):
            forward(x)
            height, joints = unpack(x)
            return np.r_[
                ((data.site_xpos[sites] - targets[index]) * 1000).ravel(),
                0.3 * (joints - posture),
                0.1 * (joints - previous),
                20 * (height - desired_height),
            ]

        def jacobian(x):
            forward(x)
            jac = np.zeros((37, 13))
            for leg, site in enumerate(sites):
                mujoco.mj_jacSite(model, data, jacp, jacr, site)
                jac[3 * leg : 3 * leg + 3, 0] = [0, 0, 1000]
                jac[3 * leg : 3 * leg + 3, 1:] = jacp[:, dofs] * 1000
            jac[12:24, 1:] = np.eye(12) * 0.3
            jac[24:36, 1:] = np.eye(12) * 0.1
            jac[36, 0] = 20
            return jac[:, 1:] if fixed_root_height else jac

        solution = least_squares(
            residual,
            np.clip(
                previous if fixed_root_height else np.r_[desired_height, previous],
                lower + 1e-8,
                upper - 1e-8,
            ),
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=80,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-7,
        )
        if not solution.success:
            raise RuntimeError(f"第 {index} 帧 IK 不收敛：{solution.message}")
        height, joints = unpack(solution.x)
        previous = joints.copy()
        result.append(np.r_[root[index, :2], height, quat[index], previous])
    return np.asarray(result)


def encode_motion(model, qpos):
    """广义速度由位姿差分获得，link 速度统一由目标 FK 雅可比传播。"""
    data = mujoco.MjData(model)
    bodies = [model.body(name).id for name in BODY_NAMES]
    positions, quaternions = [], []
    for pose in qpos:
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        positions.append(data.xpos[bodies].copy())
        quaternions.append(data.xquat[bodies].copy())
    positions, quaternions = np.asarray(positions), np.asarray(quaternions)
    for frame in range(1, len(qpos)):
        flip = np.sum(quaternions[frame] * quaternions[frame - 1], axis=-1) < 0
        quaternions[frame, flip] *= -1
    root_rotation = Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
    before = np.maximum(np.arange(len(qpos)) - 1, 0)
    after = np.minimum(np.arange(len(qpos)) + 1, len(qpos) - 1)
    root_angular = (root_rotation[after] * root_rotation[before].inv()).as_rotvec() / (
        (after - before) / FPS
    )[:, None]
    # 端点采用二阶单边导数，避免与 joint_vel/根线速度的阶数不一致。
    root_angular[0] = (
        (
            4 * (root_rotation[1] * root_rotation[0].inv()).as_rotvec()
            - (root_rotation[2] * root_rotation[0].inv()).as_rotvec()
        )
        * FPS
        / 2
    )
    root_angular[-1] = (
        (
            -4 * (root_rotation[-2] * root_rotation[-1].inv()).as_rotvec()
            + (root_rotation[-3] * root_rotation[-1].inv()).as_rotvec()
        )
        * FPS
        / 2
    )
    root_linear = np.gradient(qpos[:, :3], 1 / FPS, axis=0, edge_order=2)
    joint_velocity = np.gradient(qpos[:, 7:], 1 / FPS, axis=0, edge_order=2)
    linear, angular = np.empty_like(positions), np.empty_like(positions)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        data.qvel[:3] = root_linear[frame]
        data.qvel[3:6] = root_rotation[frame].inv().apply(root_angular[frame])
        data.qvel[6:] = joint_velocity[frame]
        mujoco.mj_fwdPosition(model, data)
        for index, body in enumerate(bodies):
            mujoco.mj_jacBody(model, data, jacp, jacr, body)
            linear[frame, index] = jacp @ data.qvel
            angular[frame, index] = jacr @ data.qvel
    return {
        "fps": np.array([FPS], dtype=np.float32),
        "joint_pos": qpos[:, 7:].astype(np.float32),
        "joint_vel": joint_velocity.astype(np.float32),
        "body_pos_w": positions.astype(np.float32),
        "body_quat_w": quaternions.astype(np.float32),
        "body_lin_vel_w": linear.astype(np.float32),
        "body_ang_vel_w": angular.astype(np.float32),
        "body_names": np.asarray(BODY_NAMES),
        "joint_names": np.asarray(JOINT_NAMES),
    }


def quality_report(model, qpos, targets, contact):
    feet = forward_feet(model, qpos[:, 7:], qpos[:, :3], qpos[:, 3:7])
    error = np.linalg.norm(feet - targets, axis=-1)
    speeds = np.linalg.norm(np.gradient(feet, 1 / FPS, axis=0)[..., :2], axis=-1)
    interior = contact.copy()
    interior[1:] &= contact[:-1]
    interior[:-1] &= contact[1:]
    data = mujoco.MjData(model)
    penetration = 0.0
    ground_id = model.geom("ground").id
    for pose in qpos:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        for collision in data.contact:
            if ground_id in (collision.geom1, collision.geom2):
                other = (
                    collision.geom2 if collision.geom1 == ground_id else collision.geom1
                )
                if "foot_collision" not in model.geom(other).name:
                    penetration = max(penetration, -float(collision.dist))
    limits = np.asarray([model.joint(name).range for name in JOINT_NAMES])
    joint_margin = np.minimum(qpos[:, 7:] - limits[:, 0], limits[:, 1] - qpos[:, 7:])
    max_speed = float(np.abs(np.gradient(qpos[:, 7:], 1 / FPS, axis=0)).max())
    report = {
        "frames": len(qpos),
        "duration_s": (len(qpos) - 1) / FPS,
        "ik_error_max_m": float(error.max()),
        "foot_bottom_min_m": float(feet[..., 2].min() - FOOT_RADIUS),
        "contact_height_error_max_m": float(
            np.abs(feet[..., 2][contact] - FOOT_RADIUS).max()
        )
        if contact.any()
        else None,
        "contact_slip_p95_m_s": float(np.quantile(speeds[interior], 0.95))
        if interior.any()
        else None,
        "nonfoot_penetration_max_m": penetration,
        "joint_limit_margin_min_rad": float(joint_margin.min()),
        "joint_speed_max_rad_s": max_speed,
        "joint_step_max_rad": float(np.abs(np.diff(qpos[:, 7:], axis=0)).max()),
        "root_height_range_m": [float(qpos[:, 2].min()), float(qpos[:, 2].max())],
        "root_height_mean_m": float(qpos[:, 2].mean()),
        "inferred_contact_fraction": contact.mean(axis=0).tolist(),
    }
    report["passed_kinematic_checks"] = bool(
        error.max() < 0.003
        and feet[..., 2].min() - FOOT_RADIUS > -0.002
        and penetration < 0.002
        and joint_margin.min() > 0.005
        and max_speed < 30
        and report["joint_step_max_rad"] < 0.5
        and interior.any()
        and report["contact_slip_p95_m_s"] < 0.1
    )
    return report, feet


def retarget_directory(source_dir: Path, source_model: Path, output_dir: Path):
    source = mujoco.MjModel.from_xml_path(str(source_model))
    target = build_model()
    reference_q, reference_root, reference_quat = sample_source(
        source_dir / "go2_stance.npz"
    )
    reference_feet = forward_feet(source, reference_q, reference_root, reference_quat)
    reference_rot = Rotation.from_quat(reference_quat[:, [1, 2, 3, 0]]).as_matrix()
    source_local = np.einsum(
        "nji,nlj->nli", reference_rot, reference_feet - reference_root[:, None]
    ).mean(axis=0)
    target_local = forward_feet(
        target,
        np.asarray([DEFAULT_JOINT_POS]),
        np.zeros((1, 3)),
        np.array([[1, 0, 0, 0]]),
    )[0]
    source_length = np.linalg.norm(source.body("FL_calf").pos) + np.linalg.norm(
        source.site("FL").pos
    )
    target_length = np.linalg.norm(target.body("FL_calf").pos) + np.linalg.norm(
        target.body("FL_foot").pos
    )
    scale = target_length / source_length
    nominal_height = FOOT_RADIUS - target_local[:, 2].min()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "method": "Go2 foot targets / stance locking / bounded MuJoCo IK",
        "source_model_sha256": hashlib.sha256(source_model.read_bytes()).hexdigest(),
        "target_model_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "retarget_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fps": FPS,
        "length_scale": scale,
        "nominal_height_m": nominal_height,
        "body_names": BODY_NAMES,
        "joint_names": JOINT_NAMES,
        "quaternion_order": "wxyz",
        "velocity_frame": "world / body origin",
        "velocity_method": "second-order generalized finite differences + link-origin MuJoCo Jacobians",
        "contact_method": "per-foot 10th percentile floor + 6mm height threshold; inferred, not force labels",
        "dynamic_tracking_validated": False,
        "clips": {},
    }
    paths = [p for p in sorted(source_dir.glob("go2_*.npz")) if "jump" not in p.stem]
    if not paths:
        raise FileNotFoundError(f"{source_dir}: 没有 Go2 NPZ")
    for path in paths:
        joints, roots, quat = sample_source(path)
        source_feet = forward_feet(source, joints, roots, quat)
        rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
        local = np.einsum("nji,nlj->nli", rot, source_feet - roots[:, None])
        root = roots.copy()
        root[:, :2] *= scale
        root[:, 2] = (
            nominal_height + (roots[:, 2] - reference_root[:, 2].mean()) * scale
        )
        feet = root[:, None] + np.einsum(
            "nij,nlj->nli", rot, target_local + (local - source_local) * scale
        )
        targets, contact = contact_targets(feet, source_feet, scale)
        qpos = solve_trajectory(target, root, quat, targets, joints)
        report, actual_feet = quality_report(target, qpos, targets, contact)
        arrays = encode_motion(target, qpos)
        arrays.update(
            foot_pos_w=actual_feet.astype(np.float32),
            contact=contact,
            foot_target_w=targets.astype(np.float32),
        )
        name = path.stem.replace("go2_", "cyberdog2_", 1)
        output = output_dir / f"{name}.npz"
        np.savez_compressed(output, **arrays)
        report.update(
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        )
        manifest["clips"][name] = report
        print(json.dumps({name: report}, ensure_ascii=False), flush=True)
    manifest["all_passed_kinematic_checks"] = all(
        v["passed_kinematic_checks"] for v in manifest["clips"].values()
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest
