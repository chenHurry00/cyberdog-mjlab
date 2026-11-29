"""核验足接触重定向、刚体速度约定和可回放文件的目标骨架。"""

# ruff: noqa: E402

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy.spatial.transform import Rotation

from cyberdog_mjlab.motion.playback import load_motion
from cyberdog_mjlab.motion.reheight import reheight_directory
from cyberdog_mjlab.motion.retarget import (
    FPS,
    build_model,
    contact_targets,
    encode_motion,
    forward_feet,
    solve_trajectory,
)
from cyberdog_mjlab.robot import DEFAULT_JOINT_POS, FOOT_RADIUS, MODEL_PATH


class CyberDog2MotionTest(unittest.TestCase):
    def test_lowered_trajectory_keeps_feet_and_requested_height(self):
        model = build_model()
        count = 16
        joints = np.tile(DEFAULT_JOINT_POS, (count, 1))
        roots = np.tile([0, 0, 0.271], (count, 1))
        quats = np.tile([1, 0, 0, 0], (count, 1))
        targets = forward_feet(model, joints, roots, quats)
        roots[:, 2] = 0.25 + 0.001 * np.sin(np.arange(count) / 4)
        solved = solve_trajectory(
            model, roots, quats, targets, joints, fixed_root_height=True
        )
        np.testing.assert_array_equal(solved[:, 2], roots[:, 2])
        feet = forward_feet(model, solved[:, 7:], roots, quats)
        self.assertLess(np.linalg.norm(feet - targets, axis=-1).max(), 1e-5)
        self.assertGreater(np.abs(solved[:, 7:] - joints).max(), 0.1)

    def test_reheight_export_preserves_contacts_and_source(self):
        original = (
            Path(__file__).resolve().parents[1]
            / "src/cyberdog_mjlab/assets/motions/cyberdog2/cyberdog2_stance.npz"
        )
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "output"
            source.mkdir()
            path = source / original.name
            with np.load(original, allow_pickle=False) as archive:
                arrays = {
                    key: archive[key][:16] if archive[key].ndim > 1 else archive[key]
                    for key in archive.files
                }
            np.savez_compressed(path, **arrays)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest = {
                "fps": FPS,
                "target_model_sha256": hashlib.sha256(
                    MODEL_PATH.read_bytes()
                ).hexdigest(),
                "clips": {
                    path.stem: {"source_sha256": "fixture", "output_sha256": digest}
                },
            }
            (source / "manifest.json").write_text(json.dumps(manifest))
            report = reheight_directory(source, output)
            self.assertTrue(report["all_passed_kinematic_checks"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            with np.load(output / path.name, allow_pickle=False) as lowered:
                np.testing.assert_array_equal(lowered["contact"], arrays["contact"])
                np.testing.assert_array_equal(
                    lowered["foot_target_w"], arrays["foot_target_w"]
                )
                np.testing.assert_array_equal(
                    lowered["body_pos_w"][:, 0, :2], arrays["body_pos_w"][:, 0, :2]
                )
                heights = lowered["body_pos_w"][:, 0, 2]
                self.assertAlmostEqual(float(heights.mean()), 0.25, places=6)
                np.testing.assert_allclose(
                    np.diff(heights), np.diff(arrays["body_pos_w"][:, 0, 2]), atol=3e-8
                )

    def test_accelerating_joint_endpoint_velocity_is_consistent(self):
        model = build_model()
        count = 20
        time = np.arange(count) / FPS
        qpos = np.zeros((count, 19))
        qpos[:, 2], qpos[:, 3] = 0.271, 1
        qpos[:, 7:] = DEFAULT_JOINT_POS
        qpos[:, 7::3] = 0
        qpos[:, 8] += 0.4 * time**2
        arrays = encode_motion(model, qpos)
        expected = np.column_stack((np.zeros(count), 0.8 * time, np.zeros(count)))
        # FL_thigh 与 FL_calf 都继承大腿的绕 Y 角速度，包含首尾帧。
        np.testing.assert_allclose(arrays["body_ang_vel_w"][:, 2], expected, atol=1e-6)
        np.testing.assert_allclose(arrays["body_ang_vel_w"][:, 3], expected, atol=1e-6)

    def test_contact_anchors_and_swing_endpoints(self):
        feet = np.zeros((30, 4, 3))
        feet[:, :, 0] = np.linspace(0, 0.3, 30)[:, None]
        source = feet.copy()
        source[:, :, 2] = 0.012
        source[10:20, :, 2] = 0.07
        targets, contact = contact_targets(feet, source, 0.7)
        self.assertTrue(contact[:10].all())
        self.assertFalse(contact[10:20].any())
        self.assertTrue(contact[20:].all())
        self.assertGreaterEqual(targets[0, 0, 0], feet[:10, 0, 0].min())
        self.assertLessEqual(targets[0, 0, 0], feet[:10, 0, 0].max())
        self.assertLess(np.ptp(targets[:10, 0, 0]), 1e-12)
        np.testing.assert_allclose(targets[..., 2][contact], FOOT_RADIUS)
        self.assertGreater(targets[15, 0, 2], FOOT_RADIUS + 0.03)
        self.assertTrue((np.diff(targets[:, 0, 0]) >= -1e-12).all())

    def test_ik_matches_reachable_feet_with_joint_limits(self):
        model = build_model()
        count = 16
        joints = np.tile(DEFAULT_JOINT_POS, (count, 1))
        joints[:, 1::3] += 0.08 * np.sin(np.arange(count)[:, None] / 6)
        roots = np.tile([0, 0, 0.271], (count, 1))
        quats = np.tile([1, 0, 0, 0], (count, 1))
        targets = forward_feet(model, joints, roots, quats)
        solved = solve_trajectory(model, roots, quats, targets, joints)
        feet = forward_feet(model, solved[:, 7:], solved[:, :3], solved[:, 3:7])
        self.assertLess(np.linalg.norm(feet - targets, axis=-1).max(), 1e-5)
        limits = model.jnt_range[1:]
        self.assertTrue((solved[:, 7:] > limits[:, 0]).all())
        self.assertTrue((solved[:, 7:] < limits[:, 1]).all())

    def test_world_body_origin_velocities_and_roundtrip(self):
        model = build_model()
        count = 30
        time = np.arange(count) / FPS
        qpos = np.zeros((count, 19))
        qpos[:, :3] = np.column_stack((0.2 * time, -0.1 * time, np.full(count, 0.271)))
        angles = np.column_stack((np.zeros(count), np.zeros(count), 0.4 * time))
        qpos[:, 3:7] = Rotation.from_rotvec(angles).as_quat()[:, [3, 0, 1, 2]]
        qpos[:, 7:] = DEFAULT_JOINT_POS
        arrays = encode_motion(model, qpos)
        omega = np.broadcast_to([0, 0, 0.4], arrays["body_ang_vel_w"].shape)
        np.testing.assert_allclose(arrays["body_ang_vel_w"], omega, atol=1e-6)
        offset = arrays["body_pos_w"] - qpos[:, None, :3]
        expected_velocity = [0.2, -0.1, 0] + np.cross(omega, offset)
        np.testing.assert_allclose(
            arrays["body_lin_vel_w"], expected_velocity, atol=1e-5
        )
        np.testing.assert_allclose(
            np.linalg.norm(arrays["body_quat_w"], axis=-1), 1, atol=1e-6
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion.npz"
            np.savez_compressed(path, **arrays)
            restored, fps = load_motion(path)
            np.testing.assert_allclose(restored, qpos, atol=1e-7)
            self.assertEqual(fps, FPS)
            arrays["body_names"][0] = "base_link"
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "不匹配"):
                load_motion(path)


if __name__ == "__main__":
    unittest.main()
