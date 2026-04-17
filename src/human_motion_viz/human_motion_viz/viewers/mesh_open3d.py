"""Open3D interactive SMPL mesh playback.

Hotkeys:
    space   pause / resume
    .       step one frame forward (paused)
    ,       step one frame back (paused)
    r       rewind to frame 0
    s       screenshot to ./out/human_viz/frame_<idx>.png
    q       quit
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np


def _ground_grid(size: float = 4.0, step: float = 0.5):
    import open3d as o3d
    pts = []
    lines = []
    n = int(size / step)
    for i in range(-n, n + 1):
        x = i * step
        pts.append([x, -size, 0.0])
        pts.append([x, size, 0.0])
        lines.append([len(pts) - 2, len(pts) - 1])
        pts.append([-size, x, 0.0])
        pts.append([size, x, 0.0])
        lines.append([len(pts) - 2, len(pts) - 1])
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
    ls.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
    ls.colors = o3d.utility.Vector3dVector(
        np.tile(np.array([[0.6, 0.6, 0.6]]), (len(lines), 1)))
    return ls


def play_mesh(
    verts: np.ndarray,         # (T, V, 3)
    faces: np.ndarray,         # (F, 3)
    fps: float,
    *,
    surface_color: Sequence[float] = (0.85, 0.75, 0.65),
    show_ground: bool = True,
    ground_size: float = 4.0,
    title: str = 'human motion',
) -> None:
    import open3d as o3d

    T = verts.shape[0]
    state = {'t': 0, 'paused': False, 'last_advance': time.time()}

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts[0].astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(np.asarray(surface_color, dtype=np.float64))

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=title, width=1024, height=768)
    vis.add_geometry(mesh)
    if show_ground:
        vis.add_geometry(_ground_grid(size=ground_size))

    opt = vis.get_render_option()
    opt.background_color = np.array([0.95, 0.95, 0.95])
    opt.light_on = True

    def _toggle_pause(_):
        state['paused'] = not state['paused']
        return False

    def _step(delta):
        def _cb(_):
            state['t'] = (state['t'] + delta) % T
            _push_frame()
            return False
        return _cb

    def _rewind(_):
        state['t'] = 0
        _push_frame()
        return False

    def _screenshot(_):
        out_dir = Path('out/human_viz')
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f'frame_{state["t"]:05d}.png'
        vis.capture_screen_image(str(path), do_render=True)
        print(f'[mesh] wrote {path}')
        return False

    vis.register_key_callback(ord(' '), _toggle_pause)
    vis.register_key_callback(ord('.'), _step(+1))
    vis.register_key_callback(ord(','), _step(-1))
    vis.register_key_callback(ord('R'), _rewind)
    vis.register_key_callback(ord('S'), _screenshot)

    def _push_frame():
        mesh.vertices = o3d.utility.Vector3dVector(verts[state['t']].astype(np.float64))
        mesh.compute_vertex_normals()
        vis.update_geometry(mesh)

    dt = 1.0 / max(fps, 1e-3)
    while True:
        if not vis.poll_events():
            break
        vis.update_renderer()
        now = time.time()
        if not state['paused'] and (now - state['last_advance']) >= dt:
            state['t'] = (state['t'] + 1) % T
            state['last_advance'] = now
            _push_frame()

    vis.destroy_window()
