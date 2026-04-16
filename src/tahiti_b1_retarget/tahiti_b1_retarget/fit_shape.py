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
    build_smpl_model,
    smpl_joints_from_params,
)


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
    kp = fk.keypoint_positions(link_pos, link_quat, link_names)[0]  # (K, 3)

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
    w = [float(p[2]) for p in cfg['joint_matches']]
    for e in (cfg.get('extend_config') or []):
        w.append(float(e.get('weight', 1.0)))
    return torch.tensor(w, dtype=torch.float32, device=device)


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
    if 'global_rot_rpy' in cfg:
        g_rpy = torch.tensor(cfg['global_rot_rpy'], dtype=torch.float32, device=device)
        g_q = R.rpy_to_quat(g_rpy).unsqueeze(0)                    # (1, 4)
    else:
        g_aa = torch.tensor(cfg.get('global_rot_axis_angle', [0.0, 0.0, 0.0]),
                            dtype=torch.float32, device=device)
        g_ang = g_aa.norm()
        if g_ang > 1e-8:
            g_q = R.axis_angle_to_quat((g_aa / g_ang).unsqueeze(0),
                                        g_ang.unsqueeze(0))
        else:
            g_q = R.identity_quat((1,), device=device, dtype=torch.float32)

    betas = torch.zeros(1, num_betas, device=device, requires_grad=True)
    log_scale = torch.zeros(1, device=device, requires_grad=True)

    iters = int(cfg['optimizer']['shape_fit']['iters'])
    lr = float(cfg['optimizer']['shape_fit']['lr'])
    opt = torch.optim.Adam([betas, log_scale], lr=lr)

    # Canonical SMPL is Y-up; AMASS clips apply a Y-up -> Z-up rotation inside
    # root_orient. To keep shape fit and motion fit in the same world frame,
    # bake that same Y-up -> Z-up rotation into global_orient for shape fit.
    y_up_to_z_up = torch.tensor([[1.5707963, 0.0, 0.0]], device=device,
                                 dtype=torch.float32)              # (1, 3)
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
        scale = torch.exp(log_scale)
        scaled = rotated * scale
        pred = scaled[0].index_select(0, smpl_idx)                 # (K, 3)
        kp_loss = (weights * (pred - target_kp).pow(2)).mean()
        # Beta regularizer keeps the shape realistic (SMPL betas are usually
        # within +-3). Without this the optimizer exploits the shape space
        # with +-50 betas that produce degenerate meshes.
        beta_reg = 0.002 * betas.pow(2).mean()
        loss = kp_loss + beta_reg
        loss.backward()
        opt.step()
        if it % 100 == 0:
            pbar.set_postfix(loss=float(loss.item()), scale=float(scale.item()))

    result = {
        'betas': betas.detach().cpu().numpy().squeeze(0),
        'scale': float(torch.exp(log_scale).detach().cpu().numpy().squeeze()),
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--urdf', required=True, type=Path)
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--smpl-model-dir', required=True, type=Path,
                    help='Folder with SMPLH_NEUTRAL.pkl / SMPLH_MALE.pkl / SMPLH_FEMALE.pkl')
    ap.add_argument('--gender', default='neutral',
                    choices=['male', 'female', 'neutral'])
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    fit_shape(args.urdf, args.config, args.smpl_model_dir, args.out,
              gender=args.gender, device_str=args.device)


if __name__ == '__main__':
    main()
