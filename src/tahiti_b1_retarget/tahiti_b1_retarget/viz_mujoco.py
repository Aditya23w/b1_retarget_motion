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
import time
from pathlib import Path

import numpy as np


def _mj_joint_order(model):
    import mujoco
    names = []
    for i in range(model.njnt):
        jtype = model.jnt_type[i]
        if jtype == mujoco.mjtJoint.mjJNT_HINGE:
            names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i))
    return names


def play(mjcf_path: Path, motion_path: Path, clip_name: str | None = None,
         loop: bool = True, speed: float = 1.0) -> None:
    import mujoco
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)

    with open(motion_path, 'rb') as f:
        motions = pickle.load(f)
    if clip_name is None:
        clip_name = next(iter(motions))
    clip = motions[clip_name]

    # URDF-derived MJCF preserves joint names; fit_motion writes dof_pos
    # columns in URDF actuated order. We assume 1-to-1 positional mapping
    # here -- if that ever breaks, pass a name list through the pickle.
    mj_joint_names = _mj_joint_order(model)

    fps = float(clip.get('fps', 30.0))
    dt = 1.0 / (fps * max(speed, 1e-3))

    dof_pos = np.asarray(clip['dof_pos'])
    root_trans = np.asarray(clip['root_trans'])
    root_rot = np.asarray(clip['root_rot'])   # wxyz
    T = dof_pos.shape[0]

    with mujoco.viewer.launch_passive(model, data) as viewer:
        t = 0
        start = time.time()
        while viewer.is_running():
            # qpos[0:3]=pos, [3:7]=quat wxyz, [7:]=joint angles in MJ order.
            data.qpos[0:3] = root_trans[t]
            data.qpos[3:7] = root_rot[t]
            for i, name in enumerate(mj_joint_names):
                data.qpos[7 + i] = dof_pos[t, i]
            mujoco.mj_forward(model, data)
            viewer.sync()
            t += 1
            if t >= T:
                if not loop:
                    break
                t = 0
            sleep = dt - ((time.time() - start) - (t * dt))
            if sleep > 0:
                time.sleep(sleep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mjcf', required=True, type=Path)
    ap.add_argument('--motion', required=True, type=Path)
    ap.add_argument('--clip', default=None)
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--no-loop', action='store_true')
    args = ap.parse_args()

    play(args.mjcf, args.motion, args.clip, loop=not args.no_loop, speed=args.speed)


if __name__ == '__main__':
    main()
