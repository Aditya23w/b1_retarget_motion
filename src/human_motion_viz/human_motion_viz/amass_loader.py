"""Self-contained AMASS .npz loader for the human visualizer.

Kept independent of `tahiti_b1_retarget.smpl_utils` so this package
runs without the retargeting code on the path.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AmassClip:
    name: str
    root_orient: np.ndarray   # (N, 3) axis-angle
    pose_body: np.ndarray     # (N, 63) axis-angle, 21 body joints
    trans: np.ndarray         # (N, 3) pelvis translation in world
    betas: np.ndarray         # (num_betas,)
    gender: str               # 'male' | 'female' | 'neutral'
    fps: float


def load_amass_npz(path: Path, num_betas: int = 10) -> AmassClip:
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    keys = data.files

    if 'root_orient' in keys and 'pose_body' in keys:
        root_orient = data['root_orient'].astype(np.float32)
        pose_body = data['pose_body'].astype(np.float32)
    elif 'poses' in keys:
        poses = data['poses'].astype(np.float32)
        root_orient = poses[:, 0:3]
        pose_body = poses[:, 3:66]
    else:
        raise ValueError(f'{path}: neither pose_body nor poses present')

    trans = data['trans'].astype(np.float32)

    if 'betas' in keys:
        betas_raw = data['betas'].astype(np.float32).reshape(-1)
    else:
        betas_raw = np.zeros(num_betas, np.float32)
    if betas_raw.size < num_betas:
        betas = np.zeros(num_betas, np.float32)
        betas[:betas_raw.size] = betas_raw
    else:
        betas = betas_raw[:num_betas]

    gender = str(data['gender']) if 'gender' in keys else 'neutral'
    fps_key = next((k for k in ('mocap_frame_rate', 'mocap_framerate') if k in keys), None)
    fps = float(data[fps_key]) if fps_key is not None else 60.0

    return AmassClip(name=path.stem, root_orient=root_orient, pose_body=pose_body,
                     trans=trans, betas=betas, gender=gender, fps=fps)


def resample_indices(src_fps: float, dst_fps: float, n_src: int) -> np.ndarray:
    if abs(src_fps - dst_fps) < 1e-3:
        return np.arange(n_src)
    duration = n_src / src_fps
    n_dst = max(1, int(round(duration * dst_fps)))
    t = np.linspace(0.0, n_src - 1, n_dst)
    return np.round(t).astype(np.int64).clip(0, n_src - 1)


def resample_clip(clip: AmassClip, dst_fps: float) -> AmassClip:
    idx = resample_indices(clip.fps, dst_fps, clip.pose_body.shape[0])
    return AmassClip(
        name=clip.name,
        root_orient=clip.root_orient[idx],
        pose_body=clip.pose_body[idx],
        trans=clip.trans[idx],
        betas=clip.betas,
        gender=clip.gender,
        fps=dst_fps,
    )
