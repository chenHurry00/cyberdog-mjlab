"""保留已重定向轨迹的落足点与时序，以固定根高度重新求解 IK。"""

import hashlib
import json
from pathlib import Path

import numpy as np

from cyberdog_mjlab.motion.playback import load_motion
from cyberdog_mjlab.motion.retarget import (
    build_model,
    encode_motion,
    quality_report,
    solve_trajectory,
)
from cyberdog_mjlab.robot import MODEL_PATH


def reheight_directory(motion_dir: Path, output_dir: Path, height: float = 0.25):
    """每段平均根高度设为 height，保留原高度起伏，输出独立数据集。"""
    if motion_dir.resolve() == output_dir.resolve():
        raise ValueError("输出目录必须与原数据目录不同")
    if not np.isfinite(height) or not 0.13 < height < 0.36:
        raise ValueError("目标平均高度必须在 0.13～0.36 m 内")
    source_manifest = motion_dir / "manifest.json"
    manifest = json.loads(source_manifest.read_text())
    if (
        hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        != manifest["target_model_sha256"]
    ):
        raise ValueError("目标模型与原数据不一致")
    source_clips = manifest.pop("clips")
    manifest.update(
        method="CyberDog2 fixed-root-height IK / unchanged foot targets and contact timing",
        input_manifest_sha256=hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        reheight_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        retarget_code_sha256=hashlib.sha256(
            Path(__file__).with_name("retarget.py").read_bytes()
        ).hexdigest(),
        nominal_height_m=height,
        root_height_mean_target_m=height,
        height_method="per-clip target mean with original vertical variation; root Z fixed during IK",
        dynamic_tracking_validated=False,
        clips={},
    )
    model = build_model()
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, provenance in source_clips.items():
        path = motion_dir / f"{name}.npz"
        input_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if input_hash != provenance["output_sha256"]:
            raise ValueError(f"{name}: 原数据 SHA256 不匹配")
        poses, fps = load_motion(path)
        if fps != manifest["fps"]:
            raise ValueError(f"{name}: 帧率与 manifest 不一致")
        with np.load(path, allow_pickle=False) as archive:
            targets = archive["foot_target_w"].astype(float)
            contact = archive["contact"].astype(bool)
        roots = poses[:, :3].copy()
        original_mean = float(roots[:, 2].mean())
        roots[:, 2] += height - original_mean
        if roots[:, 2].min() <= 0.13 or roots[:, 2].max() >= 0.36:
            raise ValueError(f"{name}: 调整后的根高度超出 IK 高度范围")
        qpos = solve_trajectory(
            model,
            roots,
            poses[:, 3:7],
            targets,
            poses[:, 7:],
            fixed_root_height=True,
            reference_posture=poses[:, 7:].mean(axis=0),
        )
        report, feet = quality_report(model, qpos, targets, contact)
        arrays = encode_motion(model, qpos)
        arrays.update(
            foot_pos_w=feet.astype(np.float32),
            contact=contact,
            foot_target_w=targets.astype(np.float32),
        )
        output = output_dir / path.name
        np.savez_compressed(output, **arrays)
        report.update(
            input_sha256=input_hash,
            source_sha256=provenance["source_sha256"],
            original_root_height_mean_m=original_mean,
            root_height_mean_error_m=abs(float(qpos[:, 2].mean()) - height),
            output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        )
        manifest["clips"][name] = report
        print(json.dumps({name: report}, ensure_ascii=False), flush=True)
    manifest["all_passed_kinematic_checks"] = bool(source_clips) and all(
        row["passed_kinematic_checks"] and row["root_height_mean_error_m"] < 1e-6
        for row in manifest["clips"].values()
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest
