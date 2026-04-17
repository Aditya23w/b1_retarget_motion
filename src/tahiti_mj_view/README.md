# tahiti_mj_view

Minimal MuJoCo viewer for the Tahiti B1 MJCF. No physics, no retargeting,
no motion playback — just opens the passive viewer so you can inspect
meshes, joint frames and collision geoms, and drag joints with the
built-in sliders.

## Layout

```
tahiti_mj_view/
├── assets/
│   ├── tahiti_b1.xml    -> b1_ros2_ws/src/tahiti_b1_retarget/assets/tahiti_b1.xml
│   └── meshes/          -> b1_ros2_ws/src/tahiti_b1_description/meshes
├── view.py
└── README.md
```

Assets are symlinks so edits to the ROS package flow through without
copies going stale.

## Install

```bash
conda activate omnih2o   # or any env with Python 3.9+
pip install mujoco
```

## Run

```bash
cd /home/aditya/b1_ros2_ws/src/tahiti_mj_view
python view.py
```

Point at a different MJCF:

```bash
python view.py --mjcf /path/to/other.xml
```

## Viewer controls (built-in)

| Action             | Mouse / Key                 |
|--------------------|-----------------------------|
| Orbit              | Left-drag                   |
| Pan                | Right-drag                  |
| Zoom               | Scroll / Shift+Middle-drag  |
| Frame on model     | Double-left-click a body    |
| Toggle left panel  | `Tab`                       |
| Toggle joint frames| `F` (in the Rendering menu) |
| Screenshot         | `Ctrl+P`                    |
| Quit               | `Esc`                       |

Drag the joint sliders in the left panel to pose the robot.
