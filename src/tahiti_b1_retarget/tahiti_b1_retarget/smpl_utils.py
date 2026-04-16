"""SMPL helpers shared by shape fit, motion fit, and preview tools.

Supports both vanilla SMPL (24-joint) and SMPL-H (52-joint) body models,
driven from AMASS stageii `.npz` files where `pose_body (N, 63)` and
`root_orient (N, 3)` are already split. We only use the 22 body joints
shared across SMPL / SMPL-H / SMPL-X, so the retargeting is model-variant
agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


# Vanilla SMPL's 24-joint body hierarchy. Indices 0..21 are identical in
# SMPL-H and SMPL-X; 22/23 (L_Hand/R_Hand) exist only in vanilla SMPL and
# are approximated to the first finger joint for SMPL-H/X at lookup time.
SMPL_JOINT_NAMES: List[str] = [
    'Pelvis', 'L_Hip', 'R_Hip', 'Spine1', 'L_Knee', 'R_Knee',
    'Spine2', 'L_Ankle', 'R_Ankle', 'Spine3', 'L_Foot', 'R_Foot',
    'Neck', 'L_Collar', 'R_Collar', 'Head', 'L_Shoulder', 'R_Shoulder',
    'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand',
]
SMPL_JOINT_INDEX: Dict[str, int] = {n: i for i, n in enumerate(SMPL_JOINT_NAMES)}


@dataclass
class AmassClip:
    """Minimal AMASS stageii clip record.

    Only the fields the retargeter consumes -- body pose, root orient,
    translation, shape, framerate, gender. Hand/jaw/eye pose ignored.
    """
    name: str
    root_orient: np.ndarray    # (N, 3)  axis-angle
    pose_body: np.ndarray      # (N, 63) axis-angle (21 body joints)
    trans: np.ndarray          # (N, 3)
    betas: np.ndarray          # (B,)  -- variable length, truncated at load
    gender: str                # 'male' | 'female' | 'neutral'
    fps: float


def load_amass_npz(path: Path, num_betas: int = 10) -> AmassClip:
    """Load an AMASS stageii `.npz`.

    Handles both `poses (N, 165|156)` style and pre-split
    `root_orient`/`pose_body` style. Falls back between `mocap_frame_rate`
    and `mocap_framerate` (spelling varies across AMASS releases).
    """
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
    betas = (data['betas'].astype(np.float32)
             if 'betas' in keys else np.zeros(num_betas, np.float32))
    betas = betas[:num_betas]

    gender = str(data['gender']) if 'gender' in keys else 'neutral'
    fps_key = next((k for k in ('mocap_frame_rate', 'mocap_framerate') if k in keys), None)
    fps = float(data[fps_key]) if fps_key is not None else 60.0

    return AmassClip(name=path.stem, root_orient=root_orient, pose_body=pose_body,
                     trans=trans, betas=betas, gender=gender, fps=fps)


def resample_indices(src_fps: float, dst_fps: float, n_src: int) -> np.ndarray:
    """Indices into the source clip that approximate a fixed destination fps."""
    if abs(src_fps - dst_fps) < 1e-3:
        return np.arange(n_src)
    duration = n_src / src_fps
    n_dst = max(1, int(round(duration * dst_fps)))
    t = np.linspace(0.0, n_src - 1, n_dst)
    return np.round(t).astype(np.int64).clip(0, n_src - 1)


def build_smpl_model(model_dir: Path, gender: str, num_betas: int = 10,
                     model_type: str = 'smpl'):
    """Construct an smplx body model.

    ``model_dir`` may be either the folder directly containing the
    pickles (e.g. ``.../data/smpl/SMPL_NEUTRAL.pkl``) or its parent
    (smplx's convention: ``model_path/<model_type>/<MODEL>_<GENDER>.pkl``).
    We auto-detect and pass the right thing to smplx.
    """
    import smplx
    model_dir = Path(model_dir)
    pkl_name = f'{model_type.upper()}_{gender.upper()}.pkl'
    if (model_dir / pkl_name).exists():
        # Direct folder: smplx wants the *parent* so it can append `<type>/`.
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


def smpl_joints_from_params(
    model,
    betas: torch.Tensor,          # (B, num_betas)
    global_orient: torch.Tensor,  # (B, 3)
    body_pose: torch.Tensor,      # (B, 63) -- 21 body joints, axis-angle
    transl: torch.Tensor,         # (B, 3)
) -> torch.Tensor:
    """Return body joint positions (B, 22, 3).

    SMPL's own ``body_pose`` is (B, 69) covering 23 joints (body_pose
    excludes the pelvis). AMASS only provides 21 (excluding the two
    hand-root joints), so we pad the last 6 dims with zeros. SMPL-H uses
    (B, 63) directly; SMPL-X too.
    """
    B = betas.shape[0]
    device = betas.device
    dtype = betas.dtype

    model_type = getattr(model, 'name', lambda: '')().lower() if callable(getattr(model, 'name', None)) else ''
    if not model_type:
        # smplx sets .name() for SMPL; fall back by class name.
        model_type = type(model).__name__.lower()

    kwargs = dict(betas=betas, global_orient=global_orient, transl=transl)

    if 'smplh' in model_type or 'smplx' in model_type:
        kwargs['body_pose'] = body_pose   # (B, 63)
        zero_hand = torch.zeros(B, 45, device=device, dtype=dtype)
        kwargs['left_hand_pose'] = zero_hand[:, :45] if 'smplh' in model_type else zero_hand[:, :45]
        kwargs['right_hand_pose'] = zero_hand
        if 'smplx' in model_type:
            kwargs['jaw_pose'] = torch.zeros(B, 3, device=device, dtype=dtype)
            kwargs['leye_pose'] = torch.zeros(B, 3, device=device, dtype=dtype)
            kwargs['reye_pose'] = torch.zeros(B, 3, device=device, dtype=dtype)
            kwargs['expression'] = torch.zeros(B, model.num_expression_coeffs,
                                               device=device, dtype=dtype)
    else:
        # vanilla SMPL: body_pose is 23 joints * 3 = 69
        pad = torch.zeros(B, 6, device=device, dtype=dtype)
        kwargs['body_pose'] = torch.cat([body_pose, pad], dim=-1)

    out = model(**kwargs)
    # Return 24 joints (includes L_Hand/R_Hand for vanilla SMPL; for SMPL-H/X
    # indices 22/23 are the first hand/finger joints -- close enough for a
    # virtual "hand center" target, good enough for retargeting).
    return out.joints[:, :24, :]
