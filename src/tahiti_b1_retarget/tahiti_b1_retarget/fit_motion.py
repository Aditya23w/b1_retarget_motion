"""Per-clip gradient IK that turns an AMASS sequence into Tahiti trajectories.

Stage 4 of the pipeline. For every AMASS `.npz` clip:

  1. Run SMPL-H forward with the shape-fit `betas` to get joint positions.
  2. Rotate from Y-up (SMPL) to Z-up (Tahiti) via `global_rot_axis_angle`.
  3. Resample to `optimizer.resample_fps` (default 30 Hz).
  4. Solve Adam IK jointly over the full trajectory:
       - keypoint MSE vs SMPL joints,
       - temporal velocity + acceleration smoothing,
       - soft hinge on joint limits,
       - root-orientation regularizer (SMPL root quat -> Tahiti root quat).
  5. Serialize `{dof_pos, root_trans, root_rot, keypoint_pos, fps}` to pickle.

All tensors live on a single device (CPU or CUDA). Each clip is
optimized as a (T, *) tensor so temporal smoothness losses are just
finite-diff tensors -- no per-frame Python loops inside the inner loop.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import yaml
from tqdm import tqdm

from . import rotations as R
from .fk_batch import TahitiFK
from .smpl_utils import (
    SMPL_JOINT_INDEX,
    SMPL_JOINT_NAMES,
    AmassClip,
    build_smpl_model,
    load_amass_npz,
    resample_indices,
    smpl_joints_from_params,
)

# Must match fit_shape.LEG_JOINT_NAMES / ARM_JOINT_NAMES (kept in sync,
# not imported to avoid circular config coupling).
LEG_JOINT_NAMES = {
    'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee',
    'L_Ankle', 'R_Ankle', 'L_Foot', 'R_Foot',
}
ARM_JOINT_NAMES = {
    'L_Collar', 'R_Collar', 'L_Shoulder', 'R_Shoulder',
    'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand',
}


# ------------------------------------------------------------------ helpers
def _load_config(path: Path) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def _keypoint_spec(cfg: dict):
    """Return (smpl_indices, link_names, local_offsets, weights).

    joint_matches entries may be [smpl, link, weight] or
    [smpl, link, weight, [ox, oy, oz]] — the optional 4th element is a
    local offset in the link frame that places the keypoint at the
    SMPL joint's anatomical position (URDF link origins rarely sit at
    the anatomical joint centre).
    """
    smpl_idx, link_names, offsets, weights = [], [], [], []
    for p in cfg['joint_matches']:
        smpl_idx.append(SMPL_JOINT_INDEX[p[0]])
        link_names.append(p[1])
        off = list(p[3]) if len(p) >= 4 else [0.0, 0.0, 0.0]
        offsets.append(off)
        weights.append(float(p[2]))
    for e in (cfg.get('extend_config') or []):
        smpl_idx.append(SMPL_JOINT_INDEX[e['smpl_match']])
        link_names.append(e['parent_link'])
        offsets.append(list(e['local_offset']))
        weights.append(float(e.get('weight', 1.0)))
    return (
        torch.tensor(smpl_idx, dtype=torch.long),
        link_names,
        torch.tensor(offsets, dtype=torch.float32),
        torch.tensor(weights, dtype=torch.float32),
    )


def _axis_angle_to_quat_np(aa: np.ndarray) -> np.ndarray:
    """Per-frame axis-angle (N, 3) -> quaternion (N, 4) wxyz."""
    ang = np.linalg.norm(aa, axis=-1, keepdims=True)
    safe_ang = np.where(ang < 1e-8, np.ones_like(ang), ang)
    axis = aa / safe_ang
    half = 0.5 * ang
    s = np.sin(half)
    w = np.cos(half)
    return np.concatenate([w, axis * s], axis=-1).astype(np.float32)


# ---------------------------------------------------------------- smpl fwd
def _smpl_joint_trajectory(
    smpl_model,
    clip: AmassClip,
    betas: torch.Tensor,           # (num_betas,)
    leg_scale: float,
    arm_scale: float,
    torso_scale: float,
    device,
    chunk: int = 256,
) -> torch.Tensor:
    """Return SMPL body joint positions for every frame (T, J, 3).

    Applies per-chain scaling around the SMPL pelvis: leg-chain joints
    are scaled by ``leg_scale``, arm-chain joints by ``arm_scale``,
    torso/neck/head by ``torso_scale``. Without a separate arm scale,
    a single "upper" scale averages arm and torso requirements and ends
    up so small (~0.66) that arm-chain keypoints collapse to within the
    robot's shoulder reach, locking the IK at joint limits.
    """
    T = clip.pose_body.shape[0]
    out = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        go = torch.from_numpy(clip.root_orient[s:e]).float().to(device)
        bp = torch.from_numpy(clip.pose_body[s:e]).float().to(device)
        tr = torch.from_numpy(clip.trans[s:e]).float().to(device)
        bt = betas.unsqueeze(0).expand(e - s, -1).to(device)
        j = smpl_joints_from_params(smpl_model, bt, go, bp, tr)   # (b, J, 3)
        out.append(j.detach())
    joints = torch.cat(out, dim=0)                                # (T, J, 3)
    J = joints.shape[1]
    names = SMPL_JOINT_NAMES[:J]
    leg_mask = torch.tensor([n in LEG_JOINT_NAMES for n in names],
                            dtype=torch.bool, device=device)
    arm_mask = torch.tensor([n in ARM_JOINT_NAMES for n in names],
                            dtype=torch.bool, device=device)
    s_leg = torch.tensor(leg_scale, device=device)
    s_arm = torch.tensor(arm_scale, device=device)
    s_tor = torch.tensor(torso_scale, device=device)
    per_joint_scale = torch.where(
        leg_mask, s_leg,
        torch.where(arm_mask, s_arm, s_tor),
    ).view(1, J, 1)
    pelvis = joints[:, 0:1, :]
    return pelvis + (joints - pelvis) * per_joint_scale


def _global_rot_quat(cfg: dict, device, dtype) -> torch.Tensor:
    """Return the SMPL->Tahiti global rotation as a (1, 4) quaternion."""
    if 'global_rot_rpy' in cfg:
        rpy = torch.tensor(cfg['global_rot_rpy'], dtype=dtype, device=device)
        return R.rpy_to_quat(rpy).unsqueeze(0)
    aa = torch.tensor(cfg.get('global_rot_axis_angle', [0.0, 0.0, 0.0]),
                      dtype=dtype, device=device)
    ang = aa.norm()
    if ang < 1e-8:
        return R.identity_quat((1,), device=device, dtype=dtype)
    return R.axis_angle_to_quat((aa / ang).unsqueeze(0), ang.unsqueeze(0))


def _rotate_joints(joints: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    # joints: (T, J, 3), q: (1, 4)
    T, J, _ = joints.shape
    q_rep = q.unsqueeze(1).expand(T, J, -1)
    return R.quat_rotate_vec(q_rep, joints)


# ---------------------------------------------------------------- IK solver
def _solve_clip_ik(
    fk: TahitiFK,
    smpl_kp_target: torch.Tensor,   # (T, K, 3)
    link_names: List[str],
    local_offsets: torch.Tensor,    # (K, 3)
    kp_weights: torch.Tensor,       # (K,)
    smpl_root_quat: torch.Tensor,   # (T, 4)  -- SMPL body->world
    cfg: dict,
    device,
) -> Dict[str, torch.Tensor]:
    import torch  # noqa (readability)
    T = smpl_kp_target.shape[0]

    # ---- init ----
    # Root position = SMPL pelvis (first keypoint) projected directly.
    root_pos = smpl_kp_target[:, 0, :].clone().detach().requires_grad_(True)
    # Root quat init: smpl_root_q composed with Tahiti<->SMPL body-frame offset.
    # This places the robot upright with the correct face direction so IK only
    # has to track per-frame limb motion, not learn the handedness mapping.
    body_offset = torch.tensor(
        cfg.get('body_frame_offset_quat', [1.0, 0.0, 0.0, 0.0]),
        dtype=smpl_kp_target.dtype, device=device,
    )
    T_frames = smpl_kp_target.shape[0]
    q_off_bcast = body_offset.unsqueeze(0).expand(T_frames, -1)
    root_quat_init = R.quat_mul(R.quat_normalize(smpl_root_quat), q_off_bcast)
    root_quat_init = R.quat_normalize(root_quat_init).detach()
    root_quat = root_quat_init.clone().requires_grad_(True)
    root_quat_init_detached = root_quat_init   # alias used by loss
    # Joint angles start at zero (straight stance), clamped into [lo, hi].
    # Mid-range init produced a catastrophic default pose on Tahiti B1
    # (hip_roll mid ~= +/-1.35 rad, knee mid ~= +0.96 rad, elbow mid
    # ~= +1.18 rad, etc.), which the smoothness regularizers then
    # locked in -- that's the "old-man crouch" symptom.
    lo = fk.joint_limits[:, 0]
    hi = fk.joint_limits[:, 1]
    zero_clamped = torch.maximum(torch.minimum(torch.zeros_like(lo), hi), lo)
    q = zero_clamped.detach().clone().to(device).unsqueeze(0).expand(T, -1).clone().requires_grad_(True)

    opt_cfg = cfg['optimizer']['motion_fit']
    iters = int(opt_cfg['iters'])
    lr = float(opt_cfg['lr'])
    w_kp = float(opt_cfg['w_keypoint'])
    w_vel = float(opt_cfg['w_smooth_vel'])
    w_acc = float(opt_cfg['w_smooth_accel'])
    w_lim = float(opt_cfg['w_joint_limit'])
    w_root = float(opt_cfg['w_root_orient'])
    # Pulls DOFs toward zero when keypoints are ambiguous -- prevents
    # the IK from drifting into bent-knee / twisted-waist poses that
    # still satisfy the loss.
    w_neutral = float(opt_cfg.get('w_neutral', 0.0))

    optim = torch.optim.Adam([root_pos, root_quat, q], lr=lr)
    kp_w = kp_weights.to(device).view(1, -1, 1)
    offs = local_offsets.to(device)

    for it in range(iters):
        optim.zero_grad()
        rq = R.quat_normalize(root_quat)
        link_pos, link_quat = fk(root_pos, rq, q)
        kp_pred = fk.keypoint_positions(link_pos, link_quat, link_names, offs)  # (T, K, 3)

        loss_kp = (kp_w * (kp_pred - smpl_kp_target).pow(2)).mean()

        if T > 1:
            vel = q[1:] - q[:-1]
            loss_vel = vel.pow(2).mean()
        else:
            loss_vel = torch.zeros((), device=device)
        if T > 2:
            acc = q[2:] - 2.0 * q[1:-1] + q[:-2]
            loss_acc = acc.pow(2).mean()
        else:
            loss_acc = torch.zeros((), device=device)

        # Soft joint limit: quadratic penalty outside [lo, hi].
        viol_lo = torch.clamp(lo.unsqueeze(0) - q, min=0.0)
        viol_hi = torch.clamp(q - hi.unsqueeze(0), min=0.0)
        loss_limit = (viol_lo.pow(2) + viol_hi.pow(2)).mean()

        # Anchor root_quat near the SMPL-derived init. Without this the IK
        # exploits root rotation to satisfy keypoints (tilts the whole
        # body forward 20-40 deg) rather than using joint rotations.
        # Cosine distance: 0 when parallel, 1 when perpendicular.
        dot = (rq * root_quat_init_detached).sum(dim=-1)
        loss_root = (1.0 - dot.abs()).mean()

        loss_neutral = q.pow(2).mean()

        loss = (w_kp * loss_kp + w_vel * loss_vel + w_acc * loss_acc
                + w_lim * loss_limit + w_root * loss_root
                + w_neutral * loss_neutral)
        loss.backward()
        optim.step()

    with torch.no_grad():
        rq = R.quat_normalize(root_quat)
        link_pos, link_quat = fk(root_pos, rq, q)
        kp_pred = fk.keypoint_positions(link_pos, link_quat, link_names, offs)
        q_clamped = torch.maximum(torch.minimum(q, hi.unsqueeze(0)), lo.unsqueeze(0))

    return {
        'dof_pos': q_clamped.detach().cpu(),
        'root_trans': root_pos.detach().cpu(),
        'root_rot': rq.detach().cpu(),
        'keypoint_pos': kp_pred.detach().cpu(),
        'final_kp_err': float((kp_pred - smpl_kp_target).pow(2).mean().sqrt().item()),
    }


# -------------------------------------------------------------------- main
def fit_motion(
    urdf_path: Path,
    config_path: Path,
    shape_fit_path: Path,
    smpl_model_dir: Path,
    clip_paths: Sequence[Path],
    out_path: Path,
    device_str: str = 'cpu',
) -> None:
    device = torch.device(device_str)
    cfg = _load_config(config_path)
    with open(shape_fit_path, 'rb') as f:
        shape = pickle.load(f)

    fk = TahitiFK(urdf_path).to(device)
    smpl_idx, link_names, offsets, weights = _keypoint_spec(cfg)
    smpl_idx = smpl_idx.to(device)

    betas = torch.from_numpy(np.asarray(shape['betas'], dtype=np.float32))
    # Per-chain scales (new); fall back sensibly for older shape pkls.
    _fallback = float(shape['scale'])
    leg_scale = float(shape.get('leg_scale', _fallback))
    _upper_fallback = float(shape.get('upper_scale', _fallback))
    arm_scale = float(shape.get('arm_scale', _upper_fallback))
    torso_scale = float(shape.get('torso_scale', _upper_fallback))
    gender = str(shape.get('gender', 'neutral'))
    model_type = str(shape.get('model_type', cfg.get('smpl_model', 'smpl')))
    smpl_model = build_smpl_model(smpl_model_dir, gender=gender,
                                  num_betas=int(shape['num_betas']),
                                  model_type=model_type).to(device)

    target_fps = float(cfg['optimizer']['resample_fps'])
    out_fps = target_fps
    g_q = _global_rot_quat(cfg, device, torch.float32)  # (1, 4)

    results: Dict[str, Dict] = {}
    for clip_path in tqdm(clip_paths, desc='clips'):
        try:
            clip = load_amass_npz(clip_path)
        except Exception as exc:
            tqdm.write(f'skip {clip_path}: {exc}')
            continue

        # Resample to target fps.
        keep = resample_indices(clip.fps, target_fps, clip.pose_body.shape[0])
        clip.pose_body = clip.pose_body[keep]
        clip.root_orient = clip.root_orient[keep]
        clip.trans = clip.trans[keep]

        # SMPL FK -> joint positions (T, J, 3). Per-chain scaled to match robot.
        joints = _smpl_joint_trajectory(smpl_model, clip, betas,
                                        leg_scale, arm_scale, torso_scale,
                                        device)
        joints = _rotate_joints(joints, g_q)

        kp_target = joints.index_select(1, smpl_idx).contiguous()  # (T, K, 3)

        # SMPL root quat rotated to Tahiti frame.
        smpl_root_q = torch.from_numpy(_axis_angle_to_quat_np(clip.root_orient)).to(device)
        smpl_root_q = R.quat_mul(g_q.expand_as(smpl_root_q), smpl_root_q)

        out = _solve_clip_ik(
            fk, kp_target, link_names, offsets, weights,
            smpl_root_q, cfg, device,
        )
        out['fps'] = out_fps
        out['source'] = str(clip_path)
        results[clip.name] = {k: (v.numpy() if hasattr(v, 'numpy') else v)
                              for k, v in out.items()}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(results, f)
    print(f'Wrote retargeted motions: {out_path}  ({len(results)} clips)')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--urdf', required=True, type=Path)
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--shape-fit', required=True, type=Path)
    ap.add_argument('--smpl-model-dir', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('clips', nargs='+', type=Path,
                    help='AMASS .npz files (or glob expanded by shell)')
    args = ap.parse_args()

    fit_motion(args.urdf, args.config, args.shape_fit,
               args.smpl_model_dir, args.clips, args.out, args.device)


if __name__ == '__main__':
    main()
