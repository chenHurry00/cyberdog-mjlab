"""验证 URDF/MJCF 动力学一致性、惯量和名义姿态的物理可行性。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mujoco
import numpy as np
from mjlab.entity import Entity

from cyberdog_mjlab.robot import (
    DEFAULT_JOINT_POS,
    EXPECTED_MASS,
    FOOT_GEOM_NAMES,
    INITIAL_HEIGHT,
    JOINT_NAMES,
    LEG_NAMES,
    MODEL_PATH,
    get_robot_cfg,
    get_spec,
)


class CyberDog2ModelTest(unittest.TestCase):
    def test_urdf_and_mjcf_have_same_dynamics(self):
        model = get_spec().compile()
        urdf = mujoco.MjModel.from_xml_path(str(MODEL_PATH.with_suffix(".urdf")))
        self.assertEqual((model.nq, model.nv), (19, 18))
        self.assertEqual(tuple(model.joint(i).name for i in range(1, 13)), JOINT_NAMES)
        self.assertAlmostEqual(float(model.body_mass.sum()), EXPECTED_MASS, places=9)
        self.assertAlmostEqual(float(urdf.body_mass.sum()), EXPECTED_MASS, places=9)
        # 不能让碰撞体的 density 意外覆盖显式惯性。
        self.assertAlmostEqual(float(model.body("trunk").mass[0]), 4.03, places=9)
        for leg in LEG_NAMES:
            self.assertAlmostEqual(
                float(model.body(leg + "_foot").mass[0]), 0.04, places=9
            )
            np.testing.assert_allclose(
                model.body(leg + "_foot").inertia, 5.776e-6, atol=1e-12
            )
        rng = np.random.default_rng(17)
        for sample in range(12):
            q = np.array(DEFAULT_JOINT_POS) + (
                0 if sample == 0 else rng.uniform(-0.15, 0.15, 12)
            )
            matrices = []
            for m in (model, urdf):
                d = mujoco.MjData(m)
                d.qpos[:7] = [0, 0, INITIAL_HEIGHT, 1, 0, 0, 0]
                d.qpos[7:] = q
                mujoco.mj_forward(m, d)
                matrix = np.empty((m.nv, m.nv))
                mujoco.mj_fullM(m, matrix, d.qM)
                self.assertGreater(np.linalg.eigvalsh(matrix)[0], 1e-6)
                matrices.append(matrix)
            np.testing.assert_allclose(matrices[0], matrices[1], atol=1e-8, rtol=1e-7)
        d = mujoco.MjData(model)
        d.qpos[7:] = DEFAULT_JOINT_POS
        mujoco.mj_forward(model, d)
        bottoms = [d.site_xpos[model.site(leg).id, 2] - 0.019 for leg in LEG_NAMES]
        self.assertTrue(all(0.0 < height < 0.01 for height in bottoms), bottoms)

    def test_pd_standing_and_contact_geometry(self):
        spec = Entity(get_robot_cfg()).spec
        spec.worldbody.add_geom(
            name="ground",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[0, 0, 0.1],
            contype=1,
            conaffinity=1,
            condim=3,
        )
        model = spec.compile()
        model.opt.timestep = 0.005
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.assertEqual(model.nu, 12)
        np.testing.assert_allclose(
            model.actuator_forcerange, np.tile([-12, 12], (12, 1))
        )
        data = mujoco.MjData(model)
        data.qpos[:7] = [0, 0, INITIAL_HEIGHT, 1, 0, 0, 0]
        data.qpos[7:] = DEFAULT_JOINT_POS
        data.ctrl[:] = DEFAULT_JOINT_POS
        foot_ids = {model.geom(name).id for name in FOOT_GEOM_NAMES}
        seen = set()
        for _ in range(2000):
            mujoco.mj_step(model, data)
            self.assertTrue(np.isfinite(data.qpos).all())
            self.assertLessEqual(np.abs(data.qfrc_actuator).max(), 12.00001)
            for contact in data.contact:
                robot_geom = (
                    contact.geom1
                    if contact.geom1 != model.geom("ground").id
                    else contact.geom2
                )
                self.assertIn(robot_geom, foot_ids)
                for geom_id in (contact.geom1, contact.geom2):
                    if geom_id in foot_ids:
                        seen.add(geom_id)
        self.assertEqual(seen, foot_ids)
        self.assertGreater(data.qpos[2], 0.20)
        self.assertGreater(abs(data.qpos[3]), np.cos(np.deg2rad(10) / 2))
        self.assertLess(np.linalg.norm(data.qvel[:6]), 0.02)
        # 名义站立不得靠机身或腿部碰撞体支撑。
        for contact in data.contact:
            robot_geom = (
                contact.geom1
                if contact.geom1 != model.geom("ground").id
                else contact.geom2
            )
            self.assertIn(robot_geom, foot_ids)


if __name__ == "__main__":
    unittest.main()
