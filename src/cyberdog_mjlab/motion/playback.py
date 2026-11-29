"""CyberDog2 NPZ 的 CPU 运动学回放和离屏视频，不执行策略或物理积分。"""

import time
from pathlib import Path
from threading import RLock

import mujoco
import numpy as np

from cyberdog_mjlab.motion.retarget import BODY_NAMES, build_model
from cyberdog_mjlab.robot import JOINT_NAMES, get_spec


def load_motion(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        motion = {key: archive[key] for key in archive.files}
    if (
        tuple(motion["body_names"]) != BODY_NAMES
        or tuple(motion["joint_names"]) != JOINT_NAMES
    ):
        raise ValueError(f"{path}: 不是本模型的 CyberDog2 轨迹，刚体/关节顺序不匹配")
    qpos = np.concatenate(
        (motion["body_pos_w"][:, 0], motion["body_quat_w"][:, 0], motion["joint_pos"]),
        axis=1,
    ).astype(float)
    fps = float(motion["fps"].item())
    if (
        qpos.ndim != 2
        or qpos.shape[1] != 19
        or len(qpos) < 2
        or not np.isfinite(qpos).all()
        or not np.isfinite(fps)
        or fps <= 0
        or not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=-1), 1, atol=1e-4)
    ):
        raise ValueError(f"{path}: 无效轨迹")
    return qpos, fps


def render_video(paths: list[Path], output: Path):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    spec = get_spec()
    spec.add_texture(
        name="floor_checker",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.86, 0.89, 0.93],
        rgb2=[0.72, 0.76, 0.82],
        width=512,
        height=512,
    )
    material = spec.add_material(
        name="floor_material", texrepeat=[5, 5], texuniform=True
    )
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_checker"
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        material="floor_material",
        contype=1,
        conaffinity=1,
    )
    spec.worldbody.add_light(pos=[1, -1, 3], dir=[-1, 1, -3], diffuse=[0.5, 0.5, 0.5])
    model = spec.compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 720
    model.vis.headlight.ambient[:] = 0.5
    model.vis.headlight.diffuse[:] = 0.8
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 1.15, -18, 135
    option = mujoco.MjvOption()
    option.geomgroup[3:] = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=720, width=960) as renderer:
        with imageio.get_writer(str(output), fps=50, quality=8) as writer:
            for path in paths:
                qpos, fps = load_motion(path)
                frames = np.minimum(
                    (np.arange(int(len(qpos) / fps * 50)) * fps / 50).astype(int),
                    len(qpos) - 1,
                )
                for index in frames:
                    data.qpos[:] = qpos[index]
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = [*data.qpos[:2], 0.18]
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    picture = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(picture)
                    draw.rectangle((0, 0, 960, 55), fill=(20, 25, 35))
                    draw.text(
                        (20, 10),
                        f"CyberDog2 | {path.stem.removeprefix('cyberdog2_')} | 1x | {index / fps:.2f}s",
                        fill="white",
                        font_size=20,
                    )
                    draw.text(
                        (20, 36),
                        "RETARGETED MOTION / KINEMATIC PLAYBACK",
                        fill=(170, 200, 220),
                    )
                    writer.append_data(np.asarray(picture))
    print(f"[INFO] video={output.resolve()}", flush=True)


def play_browser(motion_dir: Path, port: int = 8081):
    import trimesh
    import viser

    paths = {path.stem: path for path in sorted(motion_dir.glob("cyberdog2_*.npz"))}
    if not paths:
        raise FileNotFoundError(f"{motion_dir}: 没有 CyberDog2 NPZ")
    initial = "cyberdog2_forward" if "cyberdog2_forward" in paths else next(iter(paths))
    model = build_model()
    data = mujoco.MjData(model)
    server = viser.ViserServer(
        host="127.0.0.1", port=port, label="CyberDog2 Retargeted Motions"
    )
    server.scene.set_up_direction("+z")
    server.scene.add_grid(
        "/ground",
        width=20,
        height=20,
        cell_size=0.1,
        section_size=1,
        plane="xy",
        plane_opacity=1,
        plane_color=(220, 226, 235),
    )
    body_frames = {}
    for body in range(1, model.nbody):
        body_frames[body] = server.scene.add_frame(
            f"/robot/{model.body(body).name}", show_axes=False
        )
    for geom in range(model.ngeom):
        if model.geom_group[geom] != 2:
            continue
        mesh_id = model.geom_dataid[geom]
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            va, vn = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
            fa, fn = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
            vertices, faces = (
                model.mesh_vert[va : va + vn],
                model.mesh_face[fa : fa + fn],
            )
        elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SPHERE:
            sphere = trimesh.creation.icosphere(
                subdivisions=2, radius=model.geom_size[geom, 0]
            )
            vertices, faces = sphere.vertices, sphere.faces
        else:
            continue
        body = model.geom_bodyid[geom]
        server.scene.add_mesh_simple(
            f"/robot/{model.body(body).name}/{model.geom(geom).name}",
            vertices,
            faces,
            color=tuple((model.geom_rgba[geom, :3] * 255).astype(int)),
            position=model.geom_pos[geom],
            wxyz=model.geom_quat[geom],
        )
    choice = server.gui.add_dropdown("轨迹", options=list(paths), initial_value=initial)
    pause = server.gui.add_checkbox("暂停", initial_value=False)
    speed = server.gui.add_slider(
        "播放速度", min=0.25, max=2, step=0.25, initial_value=1.0
    )
    follow = server.gui.add_checkbox("相机跟随", initial_value=True)
    qpos, fps = load_motion(paths[initial])
    frame = server.gui.add_slider(
        "帧", min=0, max=len(qpos) - 1, step=1, initial_value=0
    )
    server.gui.add_markdown(
        "**运动学轨迹回放**：直接显示重定向后的 NPZ，不执行策略。片段结束后从首帧重放。"
    )
    status = server.gui.add_markdown("")
    state = {"qpos": qpos, "fps": fps, "time": 0.0}
    lock = RLock()

    @choice.on_update
    def change_motion(event):
        with lock:
            poses, rate = load_motion(paths[choice.value])
            frame.value = 0
            frame.max = len(poses) - 1
            state.update(qpos=poses, fps=rate, time=0.0)

    @frame.on_update
    def seek(event):
        if event.client is not None:
            with lock:
                pause.value = True
                state["time"] = frame.value / state["fps"]

    @server.on_client_connect
    def connect(client):
        with lock:
            root = state["qpos"][frame.value, :3]
        client.camera.position = root + [1.0, -1.0, 0.65]
        client.camera.look_at = root + [0, 0, -0.08]

    previous_root = qpos[0, :3].copy()
    previous_time = time.monotonic()
    print(
        f"[INFO] motion viewer=http://127.0.0.1:{port}, clips={len(paths)}", flush=True
    )
    while True:
        now = time.monotonic()
        elapsed, previous_time = now - previous_time, now
        with lock:
            poses, rate = state["qpos"], state["fps"]
            if not pause.value:
                state["time"] = (state["time"] + min(elapsed, 0.1) * speed.value) % (
                    len(poses) / rate
                )
                frame.value = min(int(state["time"] * rate), len(poses) - 1)
            data.qpos[:] = poses[frame.value]
            mujoco.mj_fwdPosition(model, data)
            with server.atomic():
                for body, handle in body_frames.items():
                    handle.position, handle.wxyz = data.xpos[body], data.xquat[body]
                delta = data.qpos[:3] - previous_root
                if follow.value:
                    for client in server.get_clients().values():
                        # Viser 设置 position 时会同步平移 look_at，需先保存目标。
                        look_at = np.asarray(client.camera.look_at) + delta
                        client.camera.position = (
                            np.asarray(client.camera.position) + delta
                        )
                        client.camera.look_at = look_at
                previous_root = data.qpos[:3].copy()
                status.content = (
                    f"{choice.value} · {frame.value + 1}/{len(poses)} 帧 · {rate:g} Hz"
                    f" · 机身高度 {data.qpos[2] * 100:.2f} cm"
                )
        time.sleep(0.02)
