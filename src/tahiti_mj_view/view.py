"""Pure MuJoCo viewer for the Tahiti B1 MJCF.

Launch the built-in passive viewer on the robot model. No physics, no
motion playback — just a render loop so you can inspect meshes, joint
frames and collision geoms. Use the viewer's left panel to move joints,
toggle visualisation flags and take screenshots.

    python view.py
    python view.py --mjcf /path/to/other.xml
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer


HERE = Path(__file__).resolve().parent
DEFAULT_MJCF = HERE / 'assets' / 'tahiti_b1.xml'


def view(mjcf_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 3.5
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -15.0
        viewer.cam.lookat[:] = (0.0, 0.0, 0.6)

        while viewer.is_running():
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1.0 / 60.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mjcf', type=Path, default=DEFAULT_MJCF,
                    help=f'MJCF file to load (default: {DEFAULT_MJCF})')
    args = ap.parse_args()
    view(args.mjcf)


if __name__ == '__main__':
    main()
