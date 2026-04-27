"""Fit SMPL shape (betas + uniform scale) to the Tahiti B1 skeleton.

Strategy (PHC / H2O style):
  1. Put the robot in its zero (T-ish) pose, compute keypoint positions.
  2. Put SMPL in its zero body pose with `global_orient=0`, `transl=0`.
  3. Optimize `betas` (16) and a scalar isotropic scale `s` such that the
     SMPL joints (multiplied by `s`) best match the robot keypoints.

The translation between SMPL pelvis and robot pelvis is solved by
anchoring both at the origin; only relative geometry is being fit.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml
from tqdm import trange

from . import rotations as R
from .fk_batch import TahitiFK
from .smpl_utils import (
    SMPL_JOINT_INDEX,
    SMPL_JOINT_NAMES,
    build_smpl_model,
    smpl_joints_from_params,
)

# Three pelvis-relative chains with independent scales. Humans and
# humanoids rarely share a single length ratio across the body -- an arm
# scale good for torso usually makes arms unreachable, locking the IK at
# joint limits. Three scales let each chain converge to its own value.
LEG_JOINT_NAMES = {
    'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee',
    'L_Ankle', 'R_Ankle', 'L_Foot', 'R_Foot',
}
ARM_JOINT_NAMES = {
    'L_Collar', 'R_Collar', 'L_Shoulder', 'R_Shoulder',
    'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand',
}
HEAD_JOINT_NAMES = {'Head'}
# Everything else (Pelvis + Spine1/2/3 + Neck + Collars) goes in the torso
# group. Pelvis scale is a no-op since shape fit anchors at origin.

# SMPL kinematic parent for each body joint. Used to derive the
# (child, parent) bone pairs whose lengths are matched against the URDF.
# Bone length is pose-invariant (joints rotate around their parent but the
# offset is fixed), so this is the clean signal for fitting per-chain
# scale -- in particular ``arm_scale``, which can't be solved from a T-pose
# vs URDF-zero keypoint MSE because the arms point in opposite directions.
SMPL_PARENT_MAP = {
    'L_Hip': 'Pelvis', 'R_Hip': 'Pelvis',
    'L_Knee': 'L_Hip', 'R_Knee': 'R_Hip',
    'L_Ankle': 'L_Knee', 'R_Ankle': 'R_Knee',
    'L_Foot': 'L_Ankle', 'R_Foot': 'R_Ankle',
    'Spine1': 'Pelvis', 'Spine2': 'Spine1', 'Spine3': 'Spine2',
    'Neck': 'Spine3', 'Head': 'Neck',
    'L_Collar': 'Spine3', 'R_Collar': 'Spine3',
    'L_Shoulder': 'L_Collar', 'R_Shoulder': 'R_Collar',
    'L_Elbow': 'L_Shoulder', 'R_Elbow': 'R_Shoulder',
    'L_Wrist': 'L_Elbow', 'R_Wrist': 'R_Elbow',
    'L_Hand': 'L_Wrist', 'R_Hand': 'R_Wrist',
}


def _chain_for(name: str) -> str:
    if name in LEG_JOINT_NAMES:
        return 'leg'
    if name in ARM_JOINT_NAMES:
        return 'arm'
    if name in HEAD_JOINT_NAMES:
        return 'head'
    return 'torso'


def _bone_pairs(cfg: dict, chains_allowed=('arm',)):
    """Return ``[(child_kp_idx, parent_kp_idx, chain)]`` for within-chain bones.

    Only bones whose endpoints are *both* in the configured keypoint list
    (joint_matches + extend_config), *both* lie in the same scale-chain,
    and whose chain is in ``chains_allowed`` qualify.

    Default is arm-only because that is the sole chain whose scale the
    keypoint loss cannot solve (T-pose vs URDF-zero-pose put the arms in
    opposite directions, so arm kp weights are zeroed). Including leg /
    torso bones here regresses those chains -- the kp_loss already gets
    them right and the bone term pulls ``torso_scale`` to a value that
    mis-locates Spine / Head keypoints in 3D.
    """
    names = [p[0] for p in cfg['joint_matches']]
    for e in (cfg.get('extend_config') or []):
        names.append(e['smpl_match'])
    name_to_idx = {n: i for i, n in enumerate(names)}

    bones = []
    for child, parent in SMPL_PARENT_MAP.items():
        if child not in name_to_idx or parent not in name_to_idx:
            continue
        c_chain = _chain_for(child)
        p_chain = _chain_for(parent)
        if c_chain != p_chain:
            continue
        if c_chain not in chains_allowed:
            continue
        bones.append((name_to_idx[child], name_to_idx[parent], c_chain))
    return bones


def _load_config(path: Path) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def _robot_keypoints_in_zero_pose(fk: TahitiFK, cfg: dict, device) -> torch.Tensor:
    B = 1
    root_pos = torch.zeros(B, 3, device=device)
    root_quat = torch.zeros(B, 4, device=device); root_quat[:, 0] = 1.0
    q = torch.zeros(B, fk.num_dof, device=device)
    link_pos, link_quat = fk(root_pos, root_quat, q)

    pairs = cfg['joint_matches']
    link_names = [p[1] for p in pairs]
    # Optional per-match local offset as a 4th element (see fit_motion._keypoint_spec).
    offs_primary = torch.tensor(
        [list(p[3]) if len(p) >= 4 else [0.0, 0.0, 0.0] for p in pairs],
        device=device, dtype=torch.float32,
    )
    kp = fk.keypoint_positions(link_pos, link_quat, link_names, offs_primary)[0]  # (K, 3)

    extend = cfg.get('extend_config', []) or []
    if extend:
        link_names_e = [e['parent_link'] for e in extend]
        offs = torch.tensor([e['local_offset'] for e in extend],
                            device=device, dtype=torch.float32)
        kp_e = fk.keypoint_positions(link_pos, link_quat, link_names_e, offs)[0]
        kp = torch.cat([kp, kp_e], dim=0)
    return kp  # (K, 3)


def _smpl_target_indices(cfg: dict) -> torch.Tensor:
    primary = [SMPL_JOINT_INDEX[p[0]] for p in cfg['joint_matches']]
    for e in (cfg.get('extend_config') or []):
        primary.append(SMPL_JOINT_INDEX[e['smpl_match']])
    return torch.tensor(primary, dtype=torch.long)


def _keypoint_weights(cfg: dict, device) -> torch.Tensor:
    """Keypoint weights for shape fit.

    Arm-chain keypoints (shoulders, elbows, wrists, hands) are forced to
    zero here because SMPL's canonical T-pose has arms extended laterally
    while the Tahiti URDF zero pose has arms at the sides -- no
    pelvis-relative scaling can reconcile both, and letting those
    keypoints contribute collapses ``arm_scale`` to ~0.55 which then
    makes walking arms track unreachably-close wrist targets in motion
    fit. Motion fit still uses the full weights in yaml.
    """
    w = []
    for p in cfg['joint_matches']:
        w.append(0.0 if p[0] in ARM_JOINT_NAMES else float(p[2]))
    for e in (cfg.get('extend_config') or []):
        w.append(0.0 if e['smpl_match'] in ARM_JOINT_NAMES
                 else float(e.get('weight', 1.0)))
    return torch.tensor(w, dtype=torch.float32, device=device)


def _zero_body_with_pose_modifier(cfg: dict, device) -> torch.Tensor:
    """Return a (1, 63) body_pose equal to zero except where ``smpl_pose_modifier``
    overrides specific SMPL joint axis-angles. The robot's URDF zero pose has
    arms at the sides, but SMPL's zero body_pose is a T-pose -- so without
    this preconditioning the shape fit tries to reconcile two very different
    rest poses by shrinking the upper body.
    """
    body = torch.zeros(1, 63, device=device)
    mod = cfg.get('smpl_pose_modifier') or {}
    for name, aa in mod.items():
        if name not in SMPL_JOINT_INDEX:
            continue
        smpl_j = SMPL_JOINT_INDEX[name]
        # body_pose covers SMPL joints 1..21 (pelvis excluded); joints 22/23
        # (hands) aren't in body_pose for SMPL-H/X either, skip them here.
        if smpl_j < 1 or smpl_j > 21:
            continue
        off = (smpl_j - 1) * 3
        body[0, off:off + 3] = torch.tensor(aa, dtype=body.dtype, device=device)
    return body


def fit_shape(
    urdf_path: Path,
    config_path: Path,
    smpl_model_dir: Path,
    out_path: Path,
    gender: str = 'neutral',
    num_betas: int | None = None,
    model_type: str | None = None,
    device_str: str = 'cpu',
) -> Dict:
    device = torch.device(device_str)
    cfg = _load_config(config_path)
    if num_betas is None:
        num_betas = int(cfg.get('num_betas', 10))
    if model_type is None:
        model_type = str(cfg.get('smpl_model', 'smpl'))

    fk = TahitiFK(urdf_path).to(device)
    target_kp = _robot_keypoints_in_zero_pose(fk, cfg, device).detach()  # (K, 3)
    smpl_idx = _smpl_target_indices(cfg).to(device)                      # (K,)
    weights = _keypoint_weights(cfg, device).unsqueeze(-1)               # (K, 1)

    smpl = build_smpl_model(smpl_model_dir, gender=gender, num_betas=num_betas,
                            model_type=model_type)
    smpl = smpl.to(device)
    for p in smpl.parameters():
        p.requires_grad_(False)

    # Global rotation (SMPL frame -> Tahiti frame). Prefer rpy if given.
    # This `user_q` is any extra yaw/alignment the user configures; below we
    # compose it with a fixed rotation that maps canonical SMPL body axes
    # to Tahiti body axes (see below).
    if 'global_rot_rpy' in cfg:
        g_rpy = torch.tensor(cfg['global_rot_rpy'], dtype=torch.float32, device=device)
        user_q = R.rpy_to_quat(g_rpy).unsqueeze(0)                 # (1, 4)
    else:
        g_aa = torch.tensor(cfg.get('global_rot_axis_angle', [0.0, 0.0, 0.0]),
                            dtype=torch.float32, device=device)
        g_ang = g_aa.norm()
        if g_ang > 1e-8:
            user_q = R.axis_angle_to_quat((g_aa / g_ang).unsqueeze(0),
                                           g_ang.unsqueeze(0))
        else:
            user_q = R.identity_quat((1,), device=device, dtype=torch.float32)

    # After SMPL FK with global_orient=y_up_to_z_up the joints are in a Z-up
    # frame where body-left = +X, body-forward = -Y. Tahiti body convention
    # is forward = +X, left = +Y, up = +Z -- so we need an additional +90 deg
    # rotation about Z to finish the alignment. Without this step the shape
    # fit matches robot keypoints to SMPL joints that still live in SMPL's
    # body-axis convention, and the optimizer compensates by shrinking the
    # upper-body scale (we observed upper_scale collapsing to ~0.43).
    align_q = R.rpy_to_quat(
        torch.tensor([0.0, 0.0, 1.5707963], dtype=torch.float32, device=device),
    ).unsqueeze(0)
    g_q = R.quat_normalize(R.quat_mul(user_q, align_q))

    betas = torch.zeros(1, num_betas, device=device, requires_grad=True)
    log_scale_leg = torch.zeros(1, device=device, requires_grad=True)
    log_scale_torso = torch.zeros(1, device=device, requires_grad=True)
    # log_scale_arm is now a free variable, driven by the bone-length loss
    # below. The keypoint loss still zeros arm keypoints (see
    # ``_keypoint_weights``) because T-pose vs URDF-zero arm positions
    # contradict each other -- letting kp_loss see arms collapses arm_scale.
    # Bone length is pose-invariant and provides a clean arm_scale signal.
    log_scale_arm = torch.zeros(1, device=device, requires_grad=True)

    # Per-joint mask so (J,) scaling is a cheap indexing op.
    leg_mask_cpu = torch.tensor(
        [n in LEG_JOINT_NAMES for n in SMPL_JOINT_NAMES],
        dtype=torch.bool,
    )
    arm_mask_cpu = torch.tensor(
        [n in ARM_JOINT_NAMES for n in SMPL_JOINT_NAMES],
        dtype=torch.bool,
    )
    leg_mask = leg_mask_cpu.to(device)
    arm_mask = arm_mask_cpu.to(device)

    iters = int(cfg['optimizer']['shape_fit']['iters'])
    lr = float(cfg['optimizer']['shape_fit']['lr'])
    opt = torch.optim.Adam(
        [betas, log_scale_leg, log_scale_torso, log_scale_arm], lr=lr,
    )

    # Pre-compute within-chain bone pairs and the robot's URDF zero-pose
    # bone lengths. These are constants across the optimization.
    bones = _bone_pairs(cfg)
    if bones:
        bone_child_idx = torch.tensor([b[0] for b in bones],
                                      dtype=torch.long, device=device)
        bone_parent_idx = torch.tensor([b[1] for b in bones],
                                       dtype=torch.long, device=device)
        robot_bone_len = (
            target_kp.index_select(0, bone_child_idx)
            - target_kp.index_select(0, bone_parent_idx)
        ).norm(dim=-1)                                              # (N_bones,)
    w_bone = float(cfg['optimizer']['shape_fit'].get('w_bone_length', 1.0))

    # Canonical SMPL is Y-up; AMASS clips apply a Y-up -> Z-up rotation inside
    # root_orient. To keep shape fit and motion fit in the same world frame,
    # bake that same Y-up -> Z-up rotation into global_orient for shape fit.
    y_up_to_z_up = torch.tensor([[1.5707963, 0.0, 0.0]], device=device,
                                 dtype=torch.float32)              # (1, 3)
    # Optionally precondition SMPL's rest pose (e.g. rotate arms down to
    # match robot URDF zero pose). Off by default because the axis-angles
    # in ``smpl_pose_modifier`` depend on SMPL's local joint frames and
    # need to be tuned with viz_mujoco.py before use -- default values in
    # the repo's yaml were not verified and make shape fit worse.
    if cfg.get('apply_pose_modifier_in_shape_fit', False):
        zero_body = _zero_body_with_pose_modifier(cfg, device)
    else:
        zero_body = torch.zeros(1, 63, device=device)
    zero_trans = torch.zeros(1, 3, device=device)

    pbar = trange(iters, desc='shape_fit')
    for it in pbar:
        opt.zero_grad()
        joints = smpl_joints_from_params(smpl, betas, y_up_to_z_up,
                                         zero_body, zero_trans)    # (1, J, 3)
        # Anchor SMPL pelvis at origin (so translation isn't a free variable).
        pelvis = joints[:, 0:1, :]
        anchored = joints - pelvis                                 # (1, J, 3)
        # Rotate into Tahiti body frame (yaw alignment).
        J = anchored.shape[1]
        q_rep = g_q.unsqueeze(1).expand(1, J, -1)
        rotated = R.quat_rotate_vec(q_rep, anchored)
        scale_leg = torch.exp(log_scale_leg)
        scale_torso = torch.exp(log_scale_torso)
        scale_arm = torch.exp(log_scale_arm)
        s_leg_j = scale_leg.expand(J)
        s_arm_j = scale_arm.expand(J)
        s_torso_j = scale_torso.expand(J)
        per_joint_scale = torch.where(
            leg_mask[:J], s_leg_j,
            torch.where(arm_mask[:J], s_arm_j, s_torso_j),
        )                                                           # (J,)
        scaled = rotated * per_joint_scale.view(1, J, 1)
        pred = scaled[0].index_select(0, smpl_idx)                 # (K, 3)
        kp_loss = (weights * (pred - target_kp).pow(2)).mean()

        # Bone-length residual: for each within-chain (child, parent) bone,
        # the scaled-SMPL bone length should equal the URDF bone length.
        # Since both endpoints share a chain, their scaled positions both
        # carry the same chain scale -- so ||scaled_child - scaled_parent||
        # = chain_scale * ||canonical_child - canonical_parent||, which is
        # exactly what we want to match to the URDF target.
        if bones:
            smpl_bone_len = (
                pred.index_select(0, bone_child_idx)
                - pred.index_select(0, bone_parent_idx)
            ).norm(dim=-1)
            bone_loss = (smpl_bone_len - robot_bone_len).pow(2).mean()
        else:
            bone_loss = torch.zeros((), device=device)

        # Beta regularizer keeps the shape realistic (SMPL betas are usually
        # within +-3). Without this the optimizer exploits the shape space
        # with +-50 betas that produce degenerate meshes.
        beta_reg = 0.002 * betas.pow(2).mean()
        loss = kp_loss + w_bone * bone_loss + beta_reg
        loss.backward()
        opt.step()
        if it % 100 == 0:
            pbar.set_postfix(loss=float(loss.item()),
                             s_leg=float(scale_leg.item()),
                             s_arm=float(scale_arm.item()),
                             s_tor=float(scale_torso.item()))

    leg_scale_v = float(torch.exp(log_scale_leg).detach().cpu().item())
    arm_scale_v = float(torch.exp(log_scale_arm).detach().cpu().item())
    torso_scale_v = float(torch.exp(log_scale_torso).detach().cpu().item())
    # upper_scale kept for back-compat as mean of arm/torso.
    upper_scale_v = 0.5 * (arm_scale_v + torso_scale_v)
    result = {
        'betas': betas.detach().cpu().numpy().squeeze(0),
        'scale': (leg_scale_v + arm_scale_v + torso_scale_v) / 3.0,
        'leg_scale': leg_scale_v,
        'arm_scale': arm_scale_v,
        'torso_scale': torso_scale_v,
        'upper_scale': upper_scale_v,
        'target_keypoints': target_kp.cpu().numpy(),
        'link_names': [p[1] for p in cfg['joint_matches']] +
                      [e['parent_link'] for e in (cfg.get('extend_config') or [])],
        'smpl_indices': smpl_idx.cpu().numpy(),
        'gender': gender,
        'num_betas': num_betas,
        'model_type': model_type,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(result, f)
    print(f'Wrote shape fit: {out_path}')
    return result


def main() -> None:
    from .paths import WsPaths
    ws = WsPaths.try_discover()
    ap = argparse.ArgumentParser()
    ap.add_argument('--urdf', type=Path, default=ws.urdf if ws else None)
    ap.add_argument('--config', type=Path, default=ws.config if ws else None)
    ap.add_argument('--smpl-model-dir', type=Path,
                    default=ws.smpl_dir if ws else None,
                    help='Folder with SMPL_<GENDER>.pkl (or SMPLH/SMPLX)')
    ap.add_argument('--gender', default='neutral',
                    choices=['male', 'female', 'neutral'])
    ap.add_argument('--out', type=Path,
                    default=ws.shape_pkl if ws else None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    for k in ('urdf', 'config', 'smpl_model_dir', 'out'):
        if getattr(args, k) is None:
            ap.error(f'--{k.replace("_", "-")} is required (workspace not auto-detected)')

    fit_shape(args.urdf, args.config, args.smpl_model_dir, args.out,
              gender=args.gender, device_str=args.device)


if __name__ == '__main__':
    main()
