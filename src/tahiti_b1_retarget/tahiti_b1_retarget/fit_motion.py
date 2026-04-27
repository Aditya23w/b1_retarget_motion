"""Per-clip gradient IK that turns AMASS sequences into Tahiti trajectories.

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

When ``--batch-clips N > 1``, N clips are padded to the longest length in
the group and the IK loop runs once over a (N, T_max, *) tensor with a
frame-validity mask zeroing the padding out of every loss term. This
amortizes Python / kernel-launch overhead across clips and is what gives
the >1x speedup over the per-clip path on GPU.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
    [smpl, link, weight, [ox, oy, oz]] -- the optional 4th element is a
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


# ---------------------------------------------------------------- smpl fwd
def _smpl_joints_for_batch(
    smpl_model,
    clips: List[AmassClip],
    betas: torch.Tensor,           # (num_betas,)
    leg_scale: float,
    arm_scale: float,
    torso_scale: float,
    device,
    chunk: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Run SMPL forward over the concatenated frames of every clip in the batch.

    Returns ``(joints_cat, root_quat_cat, frame_counts)`` where:
      - ``joints_cat``: ``(sum_T, J, 3)`` per-chain-scaled joint positions.
      - ``root_quat_cat``: ``(sum_T, 4)`` SMPL root-orient as wxyz quaternion.
      - ``frame_counts``: per-clip frame counts; sum equals ``sum_T``.

    Concatenating all clips lets the SMPL forward run as one batched
    operation (chunked by ``chunk`` frames for memory) instead of one
    forward per clip with separate H->D copies.
    """
    counts = [c.pose_body.shape[0] for c in clips]
    go_cat = np.concatenate([c.root_orient for c in clips], axis=0)
    bp_cat = np.concatenate([c.pose_body for c in clips], axis=0)
    tr_cat = np.concatenate([c.trans for c in clips], axis=0)

    go = torch.from_numpy(go_cat).float().to(device, non_blocking=True)
    bp = torch.from_numpy(bp_cat).float().to(device, non_blocking=True)
    tr = torch.from_numpy(tr_cat).float().to(device, non_blocking=True)
    betas_dev = betas.to(device, non_blocking=True)

    T_total = go.shape[0]
    out = []
    for s in range(0, T_total, chunk):
        e = min(T_total, s + chunk)
        bt = betas_dev.unsqueeze(0).expand(e - s, -1)
        j = smpl_joints_from_params(smpl_model, bt, go[s:e], bp[s:e], tr[s:e])
        out.append(j.detach())
    joints = torch.cat(out, dim=0)                                 # (sum_T, J, 3)

    # Per-chain scaling around the SMPL pelvis, so leg/arm/torso each get
    # their own length scale (a single global scale collapses one chain to
    # match the other two).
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
    joints = pelvis + (joints - pelvis) * per_joint_scale          # (sum_T, J, 3)

    # SMPL root-orient -> wxyz quaternion (still on host, converted in numpy
    # then uploaded once -- the per-frame trig is cheap on CPU and avoids
    # writing a torch axis_angle helper that would re-do this work).
    root_q = torch.from_numpy(_axis_angle_to_quat_np(go_cat)).to(
        device, non_blocking=True,
    )                                                              # (sum_T, 4)

    return joints, root_q, counts


# --------------------------------------------------------------- pad+stack
def _pad_and_stack(
    kp_cat: torch.Tensor,           # (sum_T, K, 3)
    root_q_cat: torch.Tensor,       # (sum_T, 4)
    counts: List[int],
    device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split concatenated per-frame tensors back into a (N, T_max, *) batch.

    Padded slots are zero (kp) or identity quaternion (root_q); the
    returned mask is True only where the clip actually has data.
    """
    N = len(counts)
    T_max = max(counts) if counts else 0
    K = kp_cat.shape[1]

    kp_pad = torch.zeros(N, T_max, K, 3, device=device, dtype=kp_cat.dtype)
    rq_pad = R.identity_quat((N, T_max), device=device, dtype=root_q_cat.dtype)
    mask = torch.zeros(N, T_max, dtype=torch.bool, device=device)

    offset = 0
    for i, T_i in enumerate(counts):
        kp_pad[i, :T_i] = kp_cat[offset:offset + T_i]
        rq_pad[i, :T_i] = root_q_cat[offset:offset + T_i]
        mask[i, :T_i] = True
        offset += T_i

    return kp_pad, rq_pad, mask


# ---------------------------------------------------------------- IK solver
def _solve_batch_ik(
    fk: TahitiFK,
    smpl_kp_target: torch.Tensor,   # (N, T_max, K, 3)
    valid_mask: torch.Tensor,       # (N, T_max) bool
    link_names: List[str],
    local_offsets: torch.Tensor,    # (K, 3)
    kp_weights: torch.Tensor,       # (K,)
    smpl_root_quat: torch.Tensor,   # (N, T_max, 4)  -- SMPL body->world
    cfg: dict,
    device,
) -> List[Dict[str, torch.Tensor]]:
    """Joint Adam IK over N clips padded to T_max.

    Padded frames are zeroed out of every loss via ``valid_mask`` so they
    don't pull the optimizer; they still occupy GPU memory but contribute
    no gradient. Loss magnitudes are normalized by valid-element count, so
    a batched run with N=1 reproduces the per-clip loss to machine precision.
    """
    N, T_max, K, _ = smpl_kp_target.shape
    num_dof = fk.num_dof
    dtype = smpl_kp_target.dtype

    # ---- init ----
    # Root position = SMPL pelvis (first keypoint) projected directly. At
    # padded slots this is just zero, which the mask discards.
    root_pos = smpl_kp_target[:, :, 0, :].clone().detach().requires_grad_(True)

    # Root quat init: smpl_root_q composed with Tahiti<->SMPL body-frame offset.
    # Places the robot upright with the correct face direction so IK only
    # has to track per-frame limb motion, not learn the handedness mapping.
    body_offset = torch.tensor(
        cfg.get('body_frame_offset_quat', [1.0, 0.0, 0.0, 0.0]),
        dtype=dtype, device=device,
    )
    q_off_bcast = body_offset.view(1, 1, 4).expand(N, T_max, 4)
    root_quat_init = R.quat_mul(R.quat_normalize(smpl_root_quat), q_off_bcast)
    root_quat_init = R.quat_normalize(root_quat_init).detach()
    root_quat = root_quat_init.clone().requires_grad_(True)

    # Joint angles start at zero (straight stance), clamped into [lo, hi].
    # Mid-range init produced a catastrophic default pose on Tahiti B1
    # (hip_roll mid ~= +/-1.35 rad, knee mid ~= +0.96 rad, etc.), which the
    # smoothness regularizers then locked in -- the "old-man crouch" symptom.
    lo = fk.joint_limits[:, 0]
    hi = fk.joint_limits[:, 1]
    zero_clamped = torch.maximum(torch.minimum(torch.zeros_like(lo), hi), lo)
    q = (zero_clamped.detach().clone().to(device)
         .view(1, 1, num_dof).expand(N, T_max, num_dof).clone()
         .requires_grad_(True))

    opt_cfg = cfg['optimizer']['motion_fit']
    iters = int(opt_cfg['iters'])
    lr = float(opt_cfg['lr'])
    w_kp = float(opt_cfg['w_keypoint'])
    w_vel = float(opt_cfg['w_smooth_vel'])
    w_acc = float(opt_cfg['w_smooth_accel'])
    w_lim = float(opt_cfg['w_joint_limit'])
    w_root = float(opt_cfg['w_root_orient'])
    # Pulls DOFs toward zero when keypoints are ambiguous -- prevents the IK
    # from drifting into bent-knee / twisted-waist poses that still satisfy
    # the kp loss.
    w_neutral = float(opt_cfg.get('w_neutral', 0.0))

    optim = torch.optim.Adam([root_pos, root_quat, q], lr=lr)
    kp_w = kp_weights.to(device).view(1, 1, -1, 1)                  # broadcasts (N,T,K,3)
    offs = local_offsets.to(device)

    # Mask reshapes. ``m`` is float for math; finite-diff masks (m_vel, m_acc)
    # require both/three frames in the window to be valid so a clip-internal
    # boundary doesn't leak garbage from an adjacent clip... but here we
    # never put two clips on the same row, so the only boundaries are
    # valid->padding within a single clip's row -- still handled correctly.
    m = valid_mask.to(dtype)                                        # (N, T_max)
    m_per = m.unsqueeze(-1)                                         # (N, T_max, 1)
    sum_m = m.sum().clamp(min=1.0)                                  # scalar
    if T_max > 1:
        m_vel = (m[:, 1:] * m[:, :-1]).unsqueeze(-1)               # (N, T_max-1, 1)
        sum_m_vel = m_vel.sum().clamp(min=1.0)
    if T_max > 2:
        m_acc = (m[:, 2:] * m[:, 1:-1] * m[:, :-2]).unsqueeze(-1)  # (N, T_max-2, 1)
        sum_m_acc = m_acc.sum().clamp(min=1.0)

    NT = N * T_max

    for _ in range(iters):
        optim.zero_grad()
        rq = R.quat_normalize(root_quat)
        # Flatten batch+time for FK; FK only cares about its outermost dim.
        link_pos, link_quat = fk(
            root_pos.view(NT, 3), rq.view(NT, 4), q.view(NT, num_dof),
        )
        kp_pred = fk.keypoint_positions(
            link_pos, link_quat, link_names, offs,
        ).view(N, T_max, K, 3)

        # Keypoint loss: sum-then-divide form so masking gives the same
        # magnitude as the unmasked .mean() when every frame is valid.
        # Denominator is total valid elements across the full tensor.
        kp_diff_sq = (kp_pred - smpl_kp_target).pow(2)              # (N, T_max, K, 3)
        loss_kp = (m.view(N, T_max, 1, 1) * kp_w * kp_diff_sq).sum() / (sum_m * K * 3)

        if T_max > 1:
            vel = q[:, 1:] - q[:, :-1]                              # (N, T_max-1, num_dof)
            loss_vel = (m_vel * vel.pow(2)).sum() / (sum_m_vel * num_dof)
        else:
            loss_vel = torch.zeros((), device=device, dtype=dtype)

        if T_max > 2:
            acc = q[:, 2:] - 2.0 * q[:, 1:-1] + q[:, :-2]
            loss_acc = (m_acc * acc.pow(2)).sum() / (sum_m_acc * num_dof)
        else:
            loss_acc = torch.zeros((), device=device, dtype=dtype)

        # Soft joint limit: quadratic penalty outside [lo, hi].
        viol_lo = torch.clamp(lo.view(1, 1, -1) - q, min=0.0)
        viol_hi = torch.clamp(q - hi.view(1, 1, -1), min=0.0)
        loss_limit = (m_per * (viol_lo.pow(2) + viol_hi.pow(2))).sum() / (sum_m * num_dof)

        # Anchor root_quat near the SMPL-derived init. Without this the IK
        # exploits root rotation to satisfy keypoints (tilts the whole body
        # forward 20-40 deg) rather than using joint rotations.
        dot = (rq * root_quat_init).sum(dim=-1)                     # (N, T_max)
        loss_root = (m * (1.0 - dot.abs())).sum() / sum_m

        loss_neutral = (m_per * q.pow(2)).sum() / (sum_m * num_dof)

        loss = (w_kp * loss_kp + w_vel * loss_vel + w_acc * loss_acc
                + w_lim * loss_limit + w_root * loss_root
                + w_neutral * loss_neutral)
        loss.backward()
        optim.step()

    with torch.no_grad():
        rq = R.quat_normalize(root_quat)
        link_pos, link_quat = fk(
            root_pos.view(NT, 3), rq.view(NT, 4), q.view(NT, num_dof),
        )
        kp_pred = fk.keypoint_positions(
            link_pos, link_quat, link_names, offs,
        ).view(N, T_max, K, 3)
        q_clamped = torch.maximum(
            torch.minimum(q, hi.view(1, 1, -1)), lo.view(1, 1, -1),
        )

    # Split the padded result back into one dict per clip, dropping padded
    # tail frames. Per-clip RMSE is computed on valid frames only.
    counts = valid_mask.sum(dim=1).tolist()
    results: List[Dict[str, torch.Tensor]] = []
    for i, T_i in enumerate(counts):
        T_i = int(T_i)
        kp_i = kp_pred[i, :T_i]
        tgt_i = smpl_kp_target[i, :T_i]
        results.append({
            'dof_pos': q_clamped[i, :T_i].detach(),
            'root_trans': root_pos[i, :T_i].detach(),
            'root_rot': rq[i, :T_i].detach(),
            'keypoint_pos': kp_i.detach(),
            'final_kp_err': (kp_i - tgt_i).pow(2).mean().sqrt().detach(),
        })
    return results


# -------------------------------------------------------------------- main
def fit_motion(
    urdf_path: Path,
    config_path: Path,
    shape_fit_path: Path,
    smpl_model_dir: Path,
    clip_paths: Sequence[Path],
    out_path: Path,
    device_str: str = 'cpu',
    batch_clips: int = 1,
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
    pbar = tqdm(total=len(clip_paths), desc='clips')
    cursor = 0
    while cursor < len(clip_paths):
        # Collect up to ``batch_clips`` successfully loaded+resampled clips.
        # Bad clips are skipped with a warning; we keep advancing the cursor
        # until we either fill the batch or hit the end of the list.
        batch_paths: List[Path] = []
        batch_clips_loaded: List[AmassClip] = []
        while cursor < len(clip_paths) and len(batch_clips_loaded) < batch_clips:
            cp = clip_paths[cursor]
            cursor += 1
            try:
                clip = load_amass_npz(cp)
            except Exception as exc:
                tqdm.write(f'skip {cp}: {exc}')
                pbar.update(1)
                continue
            keep = resample_indices(clip.fps, target_fps, clip.pose_body.shape[0])
            clip.pose_body = clip.pose_body[keep]
            clip.root_orient = clip.root_orient[keep]
            clip.trans = clip.trans[keep]
            batch_paths.append(cp)
            batch_clips_loaded.append(clip)

        if not batch_clips_loaded:
            continue

        joints_cat, root_q_cat, counts = _smpl_joints_for_batch(
            smpl_model, batch_clips_loaded, betas,
            leg_scale, arm_scale, torso_scale, device,
        )
        joints_cat = _rotate_joints(joints_cat, g_q)
        root_q_cat = R.quat_mul(g_q.expand_as(root_q_cat), root_q_cat)
        kp_cat = joints_cat.index_select(1, smpl_idx).contiguous()  # (sum_T, K, 3)

        kp_pad, rq_pad, mask = _pad_and_stack(kp_cat, root_q_cat, counts, device)

        batch_results = _solve_batch_ik(
            fk, kp_pad, mask, link_names, offsets, weights,
            rq_pad, cfg, device,
        )
        for cp, clip, res in zip(batch_paths, batch_clips_loaded, batch_results):
            res['fps'] = out_fps
            res['source'] = str(cp)
            results[clip.name] = res
        pbar.update(len(batch_clips_loaded))
    pbar.close()

    # Single drain to host: convert every device tensor to numpy in one
    # pass, after every clip has finished optimization. Keeping device
    # tensors in the inner loop lets each batch start its SMPL forward
    # without waiting on the previous batch's host-side serialization.
    serialized: Dict[str, Dict] = {}
    for name, out in results.items():
        item = {}
        for k, v in out.items():
            if torch.is_tensor(v):
                v_cpu = v.detach().cpu()
                if v_cpu.ndim == 0:
                    item[k] = float(v_cpu.item())
                else:
                    item[k] = v_cpu.numpy()
            else:
                item[k] = v
        serialized[name] = item

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(serialized, f)
    print(f'Wrote retargeted motions: {out_path}  ({len(serialized)} clips)')


def main() -> None:
    from .paths import WsPaths
    ws = WsPaths.try_discover()
    ap = argparse.ArgumentParser()
    ap.add_argument('--urdf', type=Path, default=ws.urdf if ws else None)
    ap.add_argument('--config', type=Path, default=ws.config if ws else None)
    ap.add_argument('--shape-fit', type=Path,
                    default=ws.shape_pkl if ws else None)
    ap.add_argument('--smpl-model-dir', type=Path,
                    default=ws.smpl_dir if ws else None)
    ap.add_argument('--out', type=Path,
                    default=(ws.out_dir / 'amass_raw.pkl') if ws else None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch-clips', type=int, default=8,
                    help='Number of clips solved jointly per Adam batch '
                         '(pads to T_max). Larger = better GPU utilisation '
                         'at the cost of more memory.')
    ap.add_argument('clips', nargs='+', type=Path,
                    help='AMASS .npz files (or glob expanded by shell)')
    args = ap.parse_args()
    for k in ('urdf', 'config', 'shape_fit', 'smpl_model_dir', 'out'):
        if getattr(args, k) is None:
            ap.error(f'--{k.replace("_", "-")} is required (workspace not auto-detected)')

    fit_motion(args.urdf, args.config, args.shape_fit,
               args.smpl_model_dir, args.clips, args.out, args.device,
               batch_clips=args.batch_clips)


if __name__ == '__main__':
    main()
