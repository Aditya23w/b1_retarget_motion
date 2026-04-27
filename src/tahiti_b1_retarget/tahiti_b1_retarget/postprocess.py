"""Post-processing on the retargeted motion pickle.

Applies the three fixes that every practical retargeting pipeline adds
on top of raw per-frame IK output:

  1. **Ground adjustment** -- shift root z so the lowest foot keypoint sits
     on z=0. SMPL's world origin is unrelated to the floor, so without
     this step trajectories can drift several cm under or above the plane.

  2. **Foot-skate reduction** -- detect stance frames (foot low + slow)
     and zero the horizontal residual drift on those segments. We do this
     as a cheap post-correction rather than re-solving IK; it removes the
     most visually obvious sliding. Full foot-pin IK is available via
     ``--refine-ik`` in a future pass.

  3. **Feasibility filter** -- drop clips where any of: final keypoint
     error above a threshold, sustained joint-limit saturation, or root
     acceleration spike exceed configured thresholds. Matches what H2O
     ships in ``amass_phc_filtered.pkl``.
"""
from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml


@dataclass
class FilterConfig:
    max_kp_err_m: float = 0.08          # drop clips with per-joint RMS > 8 cm
    max_root_accel: float = 80.0        # m/s^2 (sanity cap for cartwheels)
    max_limit_sat_frac: float = 0.20    # drop if >20% frames saturate any limit
    min_frames: int = 10


def _foot_indices(link_names, cfg):
    """Return (left_foot, right_foot) positions in the kp array."""
    pairs = [p[1] for p in cfg['joint_matches']] + \
            [e['parent_link'] for e in (cfg.get('extend_config') or [])]
    l = pairs.index('left_ankle_pitch_link') if 'left_ankle_pitch_link' in pairs else -1
    r = pairs.index('right_ankle_pitch_link') if 'right_ankle_pitch_link' in pairs else -1
    return l, r


def ground_adjust(root_trans: np.ndarray, kp_pos: np.ndarray,
                  foot_idx: Tuple[int, int]) -> np.ndarray:
    """Shift root z so lowest foot sample in the clip rests on z=0."""
    l, r = foot_idx
    if l < 0 and r < 0:
        return root_trans
    foot_z = []
    if l >= 0:
        foot_z.append(kp_pos[:, l, 2])
    if r >= 0:
        foot_z.append(kp_pos[:, r, 2])
    min_foot = np.min(np.concatenate(foot_z, axis=0))
    out = root_trans.copy()
    out[:, 2] -= min_foot
    return out


def reduce_foot_skate(
    kp_pos: np.ndarray,
    root_trans: np.ndarray,
    foot_idx: Tuple[int, int],
    vel_thresh: float = 0.05,
    z_thresh: float = 0.05,
) -> np.ndarray:
    """Zero horizontal drift of root across stance segments.

    Cheap approximation -- identifies frames where a foot is planted
    (low z, low horizontal velocity) and distributes the residual drift
    back into the root so the foot stays still during stance.
    """
    l, r = foot_idx
    if l < 0 and r < 0 or kp_pos.shape[0] < 2:
        return root_trans

    T = kp_pos.shape[0]
    out = root_trans.copy()

    for idx in (l, r):
        if idx < 0:
            continue
        foot = kp_pos[:, idx, :]
        vel = np.linalg.norm(np.diff(foot[:, :2], axis=0), axis=-1)
        vel = np.concatenate([[vel[0]], vel])
        stance = (foot[:, 2] < z_thresh) & (vel < vel_thresh)

        # Walk stance segments; subtract each segment's XY drift from root.
        i = 0
        while i < T:
            if not stance[i]:
                i += 1
                continue
            j = i
            while j < T and stance[j]:
                j += 1
            # foot should be constant in [i, j); current drift:
            drift = foot[i:j, :2] - foot[i, :2]   # (n, 2)
            out[i:j, :2] -= drift
            i = j
    return out


def feasibility_check(
    clip_data: Dict, fps: float, joint_limits: np.ndarray, flt: FilterConfig,
) -> Tuple[bool, str]:
    if clip_data['dof_pos'].shape[0] < flt.min_frames:
        return False, 'too_short'
    if float(clip_data['final_kp_err']) > flt.max_kp_err_m:
        return False, f'kp_err={clip_data["final_kp_err"]:.3f}'
    root = clip_data['root_trans']
    if root.shape[0] > 2:
        accel = np.linalg.norm(np.diff(root, n=2, axis=0), axis=-1) * (fps ** 2)
        if np.max(accel) > flt.max_root_accel:
            return False, f'root_accel={float(np.max(accel)):.1f}'
    q = clip_data['dof_pos']
    eps = 1e-3
    sat = ((q <= joint_limits[:, 0] + eps) | (q >= joint_limits[:, 1] - eps)).any(axis=-1)
    if sat.mean() > flt.max_limit_sat_frac:
        return False, f'limit_sat={sat.mean():.2f}'
    return True, 'ok'


# ------------------------------------------------------------------- main
def postprocess(
    in_pkl: Path, out_pkl: Path, config_path: Path, urdf_path: Path,
    filter_cfg: FilterConfig,
) -> None:
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    with open(in_pkl, 'rb') as f:
        data = pickle.load(f)

    from .urdf_kin import UrdfChain
    chain = UrdfChain(urdf_path)
    joint_limits = chain.joint_limits.astype(np.float32)

    foot_idx = _foot_indices(None, cfg)

    dropped = {}
    kept = {}
    for name, clip in data.items():
        fps = float(clip.get('fps', 30.0))
        ok, reason = feasibility_check(clip, fps, joint_limits, filter_cfg)
        if not ok:
            dropped[name] = reason
            continue
        clip['root_trans'] = ground_adjust(clip['root_trans'], clip['keypoint_pos'], foot_idx)
        clip['root_trans'] = reduce_foot_skate(
            clip['keypoint_pos'], clip['root_trans'], foot_idx)
        kept[name] = clip

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, 'wb') as f:
        pickle.dump(kept, f)
    report = {
        'n_in': len(data), 'n_kept': len(kept), 'n_dropped': len(dropped),
        'dropped': dropped,
    }
    with open(out_pkl.with_suffix('.report.yaml'), 'w') as f:
        yaml.safe_dump(report, f)
    print(f'postprocess: kept {len(kept)}/{len(data)} clips; '
          f'report -> {out_pkl.with_suffix(".report.yaml")}')


def main() -> None:
    from .paths import WsPaths
    ws = WsPaths.try_discover()
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', type=Path,
                    default=(ws.out_dir / 'amass_raw.pkl') if ws else None)
    ap.add_argument('--out', type=Path,
                    default=(ws.out_dir / 'amass_tahiti.pkl') if ws else None)
    ap.add_argument('--config', type=Path, default=ws.config if ws else None)
    ap.add_argument('--urdf', type=Path, default=ws.urdf if ws else None)
    ap.add_argument('--max-kp-err', type=float, default=0.08)
    ap.add_argument('--max-root-accel', type=float, default=80.0)
    ap.add_argument('--max-limit-sat-frac', type=float, default=0.20)
    args = ap.parse_args()
    for k in ('inp', 'out', 'config', 'urdf'):
        if getattr(args, k) is None:
            ap.error(f'--{k} is required (workspace not auto-detected)')

    flt = FilterConfig(
        max_kp_err_m=args.max_kp_err,
        max_root_accel=args.max_root_accel,
        max_limit_sat_frac=args.max_limit_sat_frac,
    )
    postprocess(args.inp, args.out, args.config, args.urdf, flt)


if __name__ == '__main__':
    main()
