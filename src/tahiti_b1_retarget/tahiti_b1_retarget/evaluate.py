"""Retargeting-quality eval against the SMPL body model.

Compares each clip's stored ``keypoint_pos`` (robot FK at the converged
DOFs) to a freshly-recomputed SMPL target trajectory built with the
shape-fit ``betas`` + per-chain scales, and reports tracking error +
basic trajectory-quality stats.

Inputs are exactly what fit_motion uses, plus the motion pickle to
score:

  python -m tahiti_b1_retarget.evaluate \\
    --motion        $OUT/amass_raw.pkl  \\  # raw IK output OR postprocessed
    --shape-fit     $OUT/shape_tahiti.pkl \\
    --urdf          $URDF \\
    --config        $CFG \\
    --smpl-model-dir $SMPL \\
    [--device cuda] [--report report.yaml] [--sat-eps 0.05]

The script prints a one-row-per-clip table to stdout and (optionally)
dumps the full per-keypoint / per-DOF breakdown to YAML.
"""
from __future__ import annotations

import argparse
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml

from .fk_batch import TahitiFK
from .fit_motion import (
    ARM_JOINT_NAMES,
    LEG_JOINT_NAMES,
    _global_rot_quat,
    _keypoint_spec,
    _load_config,
    _rotate_joints,
    _smpl_joints_for_batch,
)
from .smpl_utils import build_smpl_model, load_amass_npz, resample_indices

# Pelvis + Spines + Neck + Collars are bucketed as "torso" since none of
# them are limb endpoints. Hands map to ARM, feet to LEG (already in the
# imported sets), Head to its own row to surface neck/head tracking.
TORSO_JOINT_NAMES = {
    'Pelvis', 'Spine1', 'Spine2', 'Spine3', 'Neck', 'L_Collar', 'R_Collar',
}
HEAD_JOINT_NAMES = {'Head'}


def _chain_for(name: str) -> str:
    if name in LEG_JOINT_NAMES:
        return 'leg'
    if name in ARM_JOINT_NAMES:
        return 'arm'
    if name in HEAD_JOINT_NAMES:
        return 'head'
    return 'torso'


def _load_motion(path: Path) -> Dict[str, dict]:
    with open(path, 'rb') as f:
        return pickle.load(f)


def _load_shape(path: Path) -> dict:
    with open(path, 'rb') as f:
        return pickle.load(f)


def _shape_scales(shape: dict) -> Tuple[float, float, float]:
    fallback = float(shape['scale'])
    leg_scale = float(shape.get('leg_scale', fallback))
    upper_fallback = float(shape.get('upper_scale', fallback))
    arm_scale = float(shape.get('arm_scale', upper_fallback))
    torso_scale = float(shape.get('torso_scale', upper_fallback))
    return leg_scale, arm_scale, torso_scale


def _kp_chain_names(cfg: dict) -> Tuple[List[str], List[str]]:
    """Return (smpl_kp_names, chain_per_kp) for the K configured keypoints."""
    names: List[str] = [p[0] for p in cfg['joint_matches']]
    for e in (cfg.get('extend_config') or []):
        names.append(e['smpl_match'])
    chains = [_chain_for(n) for n in names]
    return names, chains


def _per_clip_metrics(
    kp_robot: torch.Tensor,        # (T, K, 3)
    kp_target: torch.Tensor,       # (T, K, 3)
    dof_pos: torch.Tensor,         # (T, num_dof)
    root_trans: torch.Tensor,      # (T, 3)
    fps: float,
    fk: TahitiFK,
    kp_names: List[str],
    chain_per_kp: List[str],
    sat_eps: float,
) -> dict:
    T, K, _ = kp_robot.shape
    diff = kp_robot - kp_target
    sq = diff.pow(2)                                            # (T, K, 3)

    # Overall RMSE: sqrt(mean over all elements). Matches fit_motion's
    # final_kp_err exactly when called on the same pickle.
    overall_rmse = float(sq.mean().sqrt().item())

    # MPJPE: mean L2 distance per (frame, joint), averaged.
    mpjpe = float(sq.sum(-1).sqrt().mean().item())

    # Per-keypoint RMSE: average squared error over T,xyz per joint, sqrt.
    per_kp = sq.mean(dim=(0, 2)).sqrt().cpu().numpy()           # (K,)
    per_keypoint = {kp_names[k]: float(per_kp[k]) for k in range(K)}

    # Per-chain RMSE: pool joints in the chain.
    per_chain: Dict[str, float] = {}
    for chain in ('leg', 'arm', 'torso', 'head'):
        idx = [k for k in range(K) if chain_per_kp[k] == chain]
        if not idx:
            continue
        per_chain[chain] = float(sq[:, idx, :].mean().sqrt().item())

    # Per-frame RMSE: sqrt(mean over K,xyz per frame), then percentiles.
    per_frame = sq.mean(dim=(1, 2)).sqrt().cpu().numpy()        # (T,)

    # Joint-limit saturation: % of frames where DOF is within sat_eps rad
    # of either limit. Uses the URDF limits stored on the FK module.
    lo = fk.joint_limits[:, 0].to(dof_pos.device)
    hi = fk.joint_limits[:, 1].to(dof_pos.device)
    near_lo = (dof_pos - lo.view(1, -1)).abs() < sat_eps
    near_hi = (hi.view(1, -1) - dof_pos).abs() < sat_eps
    sat_pct = (near_lo | near_hi).float().mean(dim=0).cpu().numpy() * 100.0
    sat_per_dof = {fk.actuated_names[d]: float(sat_pct[d]) for d in range(fk.num_dof)}

    # Root acceleration: 2nd-order finite diff of root_trans, scaled by fps^2.
    # Catches IK runs that sneak in superhuman pelvis dynamics.
    if T > 2:
        accel = (root_trans[2:] - 2.0 * root_trans[1:-1] + root_trans[:-2]) * (fps ** 2)
        accel_norm = accel.norm(dim=-1)
        root_accel_mean = float(accel_norm.mean().item())
        root_accel_max = float(accel_norm.max().item())
    else:
        root_accel_mean = 0.0
        root_accel_max = 0.0

    return {
        'frames': T,
        'fps': fps,
        'overall_rmse_mm': overall_rmse * 1000.0,
        'mpjpe_mm': mpjpe * 1000.0,
        'per_frame_rmse_mm': {
            'mean': float(per_frame.mean()) * 1000.0,
            'p50':  float(np.percentile(per_frame, 50)) * 1000.0,
            'p95':  float(np.percentile(per_frame, 95)) * 1000.0,
            'max':  float(per_frame.max()) * 1000.0,
        },
        'per_keypoint_rmse_mm': {k: v * 1000.0 for k, v in per_keypoint.items()},
        'per_chain_rmse_mm': {k: v * 1000.0 for k, v in per_chain.items()},
        'joint_limit_saturation_pct': sat_per_dof,
        'joint_limit_saturation_max_pct': float(sat_pct.max()) if sat_pct.size else 0.0,
        'root_accel_m_s2': {
            'mean': root_accel_mean,
            'max': root_accel_max,
        },
    }


def evaluate(
    motion_pkl: Path,
    shape_pkl: Path,
    urdf_path: Path,
    config_path: Path,
    smpl_model_dir: Path,
    device_str: str = 'cpu',
    out_yaml: Path | None = None,
    sat_eps: float = 0.05,
) -> Dict[str, dict]:
    device = torch.device(device_str)
    motion = _load_motion(motion_pkl)
    shape = _load_shape(shape_pkl)
    cfg = _load_config(config_path)

    fk = TahitiFK(urdf_path).to(device)
    smpl_idx, _link_names, _offsets, _weights = _keypoint_spec(cfg)
    smpl_idx = smpl_idx.to(device)
    g_q = _global_rot_quat(cfg, device, torch.float32)

    leg_scale, arm_scale, torso_scale = _shape_scales(shape)
    gender = str(shape.get('gender', 'neutral'))
    model_type = str(shape.get('model_type', cfg.get('smpl_model', 'smpl')))
    betas = torch.from_numpy(np.asarray(shape['betas'], dtype=np.float32))
    smpl_model = build_smpl_model(
        smpl_model_dir, gender=gender,
        num_betas=int(shape['num_betas']), model_type=model_type,
    ).to(device)

    target_fps = float(cfg['optimizer']['resample_fps'])
    kp_names, chain_per_kp = _kp_chain_names(cfg)

    clip_reports: "OrderedDict[str, dict]" = OrderedDict()
    for clip_name, m in motion.items():
        src = Path(m.get('source', ''))
        if not src.is_file():
            print(f'skip {clip_name}: source not found ({src})')
            continue
        try:
            clip = load_amass_npz(src)
        except Exception as exc:
            print(f'skip {clip_name}: {exc}')
            continue

        # Resample to the same target fps used in fit_motion so the clip
        # length matches the stored output exactly.
        keep = resample_indices(clip.fps, target_fps, clip.pose_body.shape[0])
        clip.pose_body = clip.pose_body[keep]
        clip.root_orient = clip.root_orient[keep]
        clip.trans = clip.trans[keep]

        # Recompute SMPL keypoint targets in the Tahiti world frame.
        joints_cat, _root_q_cat, _counts = _smpl_joints_for_batch(
            smpl_model, [clip], betas,
            leg_scale, arm_scale, torso_scale, device,
        )
        joints_cat = _rotate_joints(joints_cat, g_q)
        kp_target = joints_cat.index_select(1, smpl_idx).contiguous()  # (T, K, 3)

        kp_robot = torch.from_numpy(np.asarray(m['keypoint_pos'])).to(device)
        dof_pos = torch.from_numpy(np.asarray(m['dof_pos'])).to(device)
        root_trans = torch.from_numpy(np.asarray(m['root_trans'])).to(device)
        fps = float(m.get('fps', target_fps))

        # Postprocess can drop frames; trim to whichever is shorter so the
        # eval doesn't blow up on a length mismatch.
        T = min(kp_robot.shape[0], kp_target.shape[0],
                dof_pos.shape[0], root_trans.shape[0])
        kp_robot = kp_robot[:T]
        kp_target = kp_target[:T]
        dof_pos = dof_pos[:T]
        root_trans = root_trans[:T]

        clip_reports[clip_name] = _per_clip_metrics(
            kp_robot, kp_target, dof_pos, root_trans, fps,
            fk, kp_names, chain_per_kp, sat_eps,
        )

    _print_table(clip_reports)
    summary = _summary(clip_reports)
    _print_summary(summary)

    if out_yaml is not None:
        report = {
            'motion_pkl': str(motion_pkl),
            'shape_fit_pkl': str(shape_pkl),
            'sat_eps_rad': sat_eps,
            'clips': dict(clip_reports),
            'summary': summary,
        }
        out_yaml = Path(out_yaml)
        out_yaml.parent.mkdir(parents=True, exist_ok=True)
        with open(out_yaml, 'w') as f:
            yaml.safe_dump(report, f, sort_keys=False)
        print(f'\nWrote eval report: {out_yaml}')

    return clip_reports


# ---------------------------------------------------------------- reporting
def _print_table(clip_reports: Dict[str, dict]) -> None:
    if not clip_reports:
        print('(no clips evaluated)')
        return
    header = (f'\n{"clip":40s}  {"frames":>6s}  {"RMSE":>7s}  '
              f'{"MPJPE":>7s}  {"p95":>7s}  {"max":>7s}  '
              f'{"sat":>6s}  {"a_max":>7s}')
    print(header)
    print('-' * len(header))
    for name, r in clip_reports.items():
        print(f'{name[:40]:40s}  {r["frames"]:6d}  '
              f'{r["overall_rmse_mm"]:6.1f}m  '
              f'{r["mpjpe_mm"]:6.1f}m  '
              f'{r["per_frame_rmse_mm"]["p95"]:6.1f}m  '
              f'{r["per_frame_rmse_mm"]["max"]:6.1f}m  '
              f'{r["joint_limit_saturation_max_pct"]:5.1f}%  '
              f'{r["root_accel_m_s2"]["max"]:6.1f}')


def _summary(clip_reports: Dict[str, dict]) -> dict:
    if not clip_reports:
        return {'total_clips': 0}
    rmses = np.array([r['overall_rmse_mm'] for r in clip_reports.values()])
    sat_max = np.array([r['joint_limit_saturation_max_pct']
                        for r in clip_reports.values()])
    accel_max = np.array([r['root_accel_m_s2']['max']
                          for r in clip_reports.values()])
    worst = sorted(clip_reports.items(),
                   key=lambda kv: -kv[1]['overall_rmse_mm'])[:5]
    return {
        'total_clips': int(len(clip_reports)),
        'rmse_mm': {
            'mean':   float(rmses.mean()),
            'median': float(np.median(rmses)),
            'p95':    float(np.percentile(rmses, 95)),
            'max':    float(rmses.max()),
        },
        'pass_rmse_50mm': int((rmses < 50.0).sum()),
        'pass_rmse_80mm': int((rmses < 80.0).sum()),
        'sat_max_pct': {
            'mean': float(sat_max.mean()),
            'max':  float(sat_max.max()),
        },
        'root_accel_max_m_s2': {
            'mean': float(accel_max.mean()),
            'max':  float(accel_max.max()),
        },
        'worst_clips': [
            {'name': name, 'rmse_mm': float(r['overall_rmse_mm'])}
            for name, r in worst
        ],
    }


def _print_summary(summary: dict) -> None:
    n = summary.get('total_clips', 0)
    if n == 0:
        return
    rmse = summary['rmse_mm']
    print(f'\nSummary ({n} clip{"" if n == 1 else "s"}):')
    print(f'  RMSE  mean={rmse["mean"]:6.1f}mm  median={rmse["median"]:6.1f}mm  '
          f'p95={rmse["p95"]:6.1f}mm  max={rmse["max"]:6.1f}mm')
    print(f'  pass <50mm: {summary["pass_rmse_50mm"]:4d} / {n}')
    print(f'  pass <80mm: {summary["pass_rmse_80mm"]:4d} / {n}')
    sm = summary['sat_max_pct']
    am = summary['root_accel_max_m_s2']
    print(f'  joint sat (max-DOF %): mean={sm["mean"]:5.1f}%  max={sm["max"]:5.1f}%')
    print(f'  root accel (max m/s^2): mean={am["mean"]:6.1f}  max={am["max"]:6.1f}')
    print('  worst clips:')
    for w in summary['worst_clips']:
        print(f'    {w["rmse_mm"]:6.1f}mm  {w["name"]}')


# -------------------------------------------------------------------- main
def main() -> None:
    from .paths import WsPaths
    ws = WsPaths.try_discover()
    ap = argparse.ArgumentParser()
    ap.add_argument('--motion', type=Path,
                    default=(ws.out_dir / 'amass_tahiti.pkl') if ws else None)
    ap.add_argument('--shape-fit', type=Path,
                    default=ws.shape_pkl if ws else None)
    ap.add_argument('--urdf', type=Path, default=ws.urdf if ws else None)
    ap.add_argument('--config', type=Path, default=ws.config if ws else None)
    ap.add_argument('--smpl-model-dir', type=Path,
                    default=ws.smpl_dir if ws else None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--report', type=Path,
                    default=(ws.out_dir / 'eval.yaml') if ws else None,
                    help='Optional YAML output with the full per-keypoint / '
                         'per-DOF breakdown.')
    ap.add_argument('--sat-eps', type=float, default=0.05,
                    help='Radians of slack from a joint limit considered '
                         '"saturated". Default 0.05 (~3 deg).')
    args = ap.parse_args()
    for k in ('motion', 'shape_fit', 'urdf', 'config', 'smpl_model_dir'):
        if getattr(args, k) is None:
            ap.error(f'--{k.replace("_", "-")} is required (workspace not auto-detected)')
    evaluate(
        args.motion, args.shape_fit, args.urdf, args.config,
        args.smpl_model_dir,
        device_str=args.device,
        out_yaml=args.report,
        sat_eps=args.sat_eps,
    )


if __name__ == '__main__':
    main()
