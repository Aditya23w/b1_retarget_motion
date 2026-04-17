"""SMPL build + batched forward, returning vertices, joints, and faces.

Self-contained -- no dependency on the retargeting package. Mirrors the
loading conventions in tahiti_b1_retarget.smpl_utils so the same SMPL
model directory works for both.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


# 22 body joints shared across SMPL / SMPL-H / SMPL-X. The bone list is
# pelvis-rooted parent→child pairs, used by the skeleton viewer.
SMPL_BONES = [
    (0, 1), (0, 2), (0, 3),
    (1, 4), (4, 7), (7, 10),
    (2, 5), (5, 8), (8, 11),
    (3, 6), (6, 9), (9, 12),
    (12, 13), (12, 14), (12, 15),
    (13, 16), (16, 18), (18, 20),
    (14, 17), (17, 19), (19, 21),
]


@dataclass
class PosedClip:
    verts: np.ndarray     # (T, V, 3)
    joints: np.ndarray    # (T, J, 3)  J = 22
    faces: np.ndarray     # (F, 3) int
    fps: float


def build_smpl_model(model_dir: Path, gender: str, num_betas: int = 10,
                     model_type: str = 'smpl'):
    import smplx
    model_dir = Path(model_dir)
    pkl_name = f'{model_type.upper()}_{gender.upper()}.pkl'
    if (model_dir / pkl_name).exists():
        model_path = str(model_dir.parent)
    else:
        model_path = str(model_dir)

    kwargs = dict(
        model_path=model_path,
        model_type=model_type,
        gender=gender,
        num_betas=num_betas,
        ext='pkl',
    )
    if model_type in ('smplh', 'smplx'):
        kwargs.update(use_pca=False, flat_hand_mean=True)
    return smplx.create(**kwargs)


def pose_clip(
    model,
    *,
    pose_body: np.ndarray,        # (T, 63)
    root_orient: np.ndarray,      # (T, 3)
    trans: np.ndarray,            # (T, 3)
    betas: np.ndarray,            # (num_betas,)
    fps: float,
    batch_size: int = 256,
    device: str = 'cpu',
) -> PosedClip:
    """Run SMPL forward over every frame and stack vertices + joints."""
    T = pose_body.shape[0]
    dev = torch.device(device)
    model = model.to(dev)

    pb = torch.from_numpy(pose_body).to(dev)
    ro = torch.from_numpy(root_orient).to(dev)
    tr = torch.from_numpy(trans).to(dev)
    betas_t = torch.from_numpy(betas).to(dev).unsqueeze(0)  # (1, B)

    model_name = type(model).__name__.lower()
    is_smpl_vanilla = ('smplh' not in model_name) and ('smplx' not in model_name)

    verts_chunks = []
    joints_chunks = []

    with torch.no_grad():
        for s in range(0, T, batch_size):
            e = min(s + batch_size, T)
            n = e - s
            kwargs = dict(
                betas=betas_t.expand(n, -1),
                global_orient=ro[s:e],
                transl=tr[s:e],
            )
            if is_smpl_vanilla:
                pad = torch.zeros(n, 6, device=dev, dtype=pb.dtype)
                kwargs['body_pose'] = torch.cat([pb[s:e], pad], dim=-1)
            else:
                kwargs['body_pose'] = pb[s:e]
                zero_hand = torch.zeros(n, 45, device=dev, dtype=pb.dtype)
                kwargs['left_hand_pose'] = zero_hand
                kwargs['right_hand_pose'] = zero_hand
                if 'smplx' in model_name:
                    kwargs['jaw_pose'] = torch.zeros(n, 3, device=dev, dtype=pb.dtype)
                    kwargs['leye_pose'] = torch.zeros(n, 3, device=dev, dtype=pb.dtype)
                    kwargs['reye_pose'] = torch.zeros(n, 3, device=dev, dtype=pb.dtype)
                    kwargs['expression'] = torch.zeros(
                        n, model.num_expression_coeffs, device=dev, dtype=pb.dtype)

            out = model(**kwargs)
            verts_chunks.append(out.vertices.cpu().numpy())
            joints_chunks.append(out.joints[:, :22, :].cpu().numpy())

    verts = np.concatenate(verts_chunks, axis=0).astype(np.float32)
    joints = np.concatenate(joints_chunks, axis=0).astype(np.float32)
    faces = np.asarray(model.faces, dtype=np.int32)
    return PosedClip(verts=verts, joints=joints, faces=faces, fps=fps)


def load_betas_override(path: Path, num_betas: int) -> Optional[np.ndarray]:
    """Pull `betas` out of a shape-fit pickle (e.g. out/shape_tahiti.pkl)."""
    import pickle
    with open(path, 'rb') as f:
        d = pickle.load(f)
    if 'betas' not in d:
        raise KeyError(f'{path}: no "betas" key in shape pickle')
    b = np.asarray(d['betas'], dtype=np.float32).reshape(-1)
    out = np.zeros(num_betas, dtype=np.float32)
    out[:min(num_betas, b.size)] = b[:num_betas]
    return out
