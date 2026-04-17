"""Matplotlib 3D skeleton playback. No GL deps, runs anywhere."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..smpl_pose import SMPL_BONES


def _equal_axes(ax, joints: np.ndarray, pad: float = 0.3) -> None:
    mins = joints.reshape(-1, 3).min(axis=0)
    maxs = joints.reshape(-1, 3).max(axis=0)
    center = 0.5 * (mins + maxs)
    span = (maxs - mins).max() * 0.5 + pad
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(0.0, max(2.0, center[2] + span))


def play_skeleton(
    joints: np.ndarray,        # (T, 22, 3)
    fps: float,
    *,
    save: Optional[Path] = None,
    bone_color: str = '#1f77b4',
    joint_color: str = '#d62728',
    point_size: float = 30.0,
    line_width: float = 2.0,
    title: str = 'human motion',
) -> None:
    import matplotlib
    if save is not None:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    T = joints.shape[0]

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    _equal_axes(ax, joints)

    scat = ax.scatter(joints[0, :, 0], joints[0, :, 1], joints[0, :, 2],
                      c=joint_color, s=point_size, depthshade=False)
    bone_lines = []
    for (a, b) in SMPL_BONES:
        ln, = ax.plot(
            [joints[0, a, 0], joints[0, b, 0]],
            [joints[0, a, 1], joints[0, b, 1]],
            [joints[0, a, 2], joints[0, b, 2]],
            color=bone_color, linewidth=line_width)
        bone_lines.append(ln)

    frame_text = ax.text2D(0.02, 0.97, '', transform=ax.transAxes)

    def update(t: int):
        scat._offsets3d = (joints[t, :, 0], joints[t, :, 1], joints[t, :, 2])
        for ln, (a, b) in zip(bone_lines, SMPL_BONES):
            ln.set_data_3d(
                [joints[t, a, 0], joints[t, b, 0]],
                [joints[t, a, 1], joints[t, b, 1]],
                [joints[t, a, 2], joints[t, b, 2]])
        frame_text.set_text(f'frame {t + 1}/{T}  ({(t + 1) / fps:.2f}s)')
        return [scat, *bone_lines, frame_text]

    interval_ms = 1000.0 / max(fps, 1e-3)
    anim = FuncAnimation(fig, update, frames=T, interval=interval_ms,
                         blit=False, repeat=True)

    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        if save.suffix.lower() == '.gif':
            anim.save(str(save), writer='pillow', fps=fps)
        else:
            anim.save(str(save), writer='ffmpeg', fps=fps)
        print(f'[skeleton] wrote {save}')
    else:
        plt.show()
