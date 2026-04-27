"""Play back a retargeted motion pickle in the MuJoCo viewer.

Use this as your visual sanity check after every pipeline stage:

    python -m tahiti_b1_retarget.viz_mujoco \
        --mjcf  src/tahiti_b1_retarget/assets/tahiti_b1.xml \
        --motion out/amass_tahiti.pkl \
        --clip  SomeClipName

Without `--clip` it plays the first clip in the pickle. The root free
joint is written as qpos[0:7] = (xyz, wxyz). Actuated joints are looked
up by name so the order of columns in the motion pickle can differ from
MuJoCo's internal order.
"""
from __future__ import annotations

import argparse
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np


_SCENE_WRAPPER = """<mujoco model="tahiti_b1_scene">
  <include file="{robot_file}"/>

  <visual>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="135" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient"
             rgb1="0.55 0.70 0.85" rgb2="0.10 0.15 0.25"
             width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge"
             rgb1="0.25 0.30 0.35" rgb2="0.18 0.22 0.28"
             markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true"
              texrepeat="5 5" reflectance="0.15"/>
  </asset>

  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" directional="true"
           diffuse="0.8 0.8 0.8" specular="0.3 0.3 0.3"/>
    <light pos="2 2 3" dir="-1 -1 -1"
           diffuse="0.4 0.4 0.4" specular="0.1 0.1 0.1"/>
    <geom name="floor" type="plane" size="0 0 0.05"
          material="groundplane" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>
"""


def _mj_joint_order(model):
    import mujoco
    names = []
    for i in range(model.njnt):
        jtype = model.jnt_type[i]
        if jtype == mujoco.mjtJoint.mjJNT_HINGE:
            names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i))
    return names


def _build_scene_model(mjcf_path: Path):
    """Wrap the robot MJCF with a lit scene (skybox, ground, lights).

    Writes a temporary wrapper XML next to the robot file so `<include>`
    and relative `meshdir` resolve correctly, then compiles that.
    """
    import mujoco
    mjcf_path = mjcf_path.resolve()
    wrapper_xml = _SCENE_WRAPPER.format(robot_file=mjcf_path.name)
    with tempfile.NamedTemporaryFile(
            mode='w', suffix='.xml', dir=str(mjcf_path.parent),
            prefix='_scene_', delete=False) as f:
        f.write(wrapper_xml)
        wrapper_path = Path(f.name)
    try:
        return mujoco.MjModel.from_xml_path(str(wrapper_path))
    finally:
        wrapper_path.unlink(missing_ok=True)


def _body_id(model, name: str) -> int:
    import mujoco
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def play(mjcf_path: Path, motion_path: Path, clip_name: str | None = None,
         loop: bool = True, speed: float = 1.0,
         track_body: str = 'pelvis', z_offset: float = 0.0) -> None:
    import mujoco
    import mujoco.viewer

    model = _build_scene_model(mjcf_path)
    data = mujoco.MjData(model)

    with open(motion_path, 'rb') as f:
        motions = pickle.load(f)
    if clip_name is None:
        clip_name = next(iter(motions))
    clip = motions[clip_name]

    mj_joint_names = _mj_joint_order(model)

    fps = float(clip.get('fps', 30.0))
    dt = 1.0 / (fps * max(speed, 1e-3))

    dof_pos = np.asarray(clip['dof_pos'])
    root_trans = np.asarray(clip['root_trans']).copy()
    root_trans[:, 2] += float(z_offset)
    root_rot = np.asarray(clip['root_rot'])   # wxyz
    T = dof_pos.shape[0]
    n_dof = len(mj_joint_names)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        track_id = _body_id(model, track_body)
        if track_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = track_id
            viewer.cam.distance = 3.5
            viewer.cam.elevation = -15.0
            viewer.cam.azimuth = 135.0

        t = 0
        next_frame = time.monotonic()
        while viewer.is_running():
            data.qpos[0:3] = root_trans[t]
            data.qpos[3:7] = root_rot[t]
            data.qpos[7:7 + n_dof] = dof_pos[t, :n_dof]
            mujoco.mj_forward(model, data)
            viewer.sync()

            t += 1
            if t >= T:
                if not loop:
                    break
                t = 0

            next_frame += dt
            slack = next_frame - time.monotonic()
            if slack > 0:
                time.sleep(slack)
            elif slack < -0.5:
                # Fell far behind (e.g. viewer paused, window dragged); drop
                # accumulated debt so we never fast-forward to "catch up".
                next_frame = time.monotonic()


def main() -> None:
    from .paths import WsPaths
    ws = WsPaths.try_discover()
    ap = argparse.ArgumentParser()
    ap.add_argument('--mjcf', type=Path, default=ws.mjcf if ws else None)
    ap.add_argument('--motion', type=Path,
                    default=(ws.out_dir / 'amass_tahiti.pkl') if ws else None)
    ap.add_argument('--clip', default=None)
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--no-loop', action='store_true')
    ap.add_argument('--track-body', default='pelvis')
    ap.add_argument('--z-offset', type=float, default=0.06,
                    help='add this (m) to root z each frame; use negative to lower.')
    args = ap.parse_args()
    for k in ('mjcf', 'motion'):
        if getattr(args, k) is None:
            ap.error(f'--{k} is required (workspace not auto-detected)')

    play(args.mjcf, args.motion, args.clip,
         loop=not args.no_loop, speed=args.speed,
         track_body=args.track_body, z_offset=args.z_offset)


if __name__ == '__main__':
    main()
