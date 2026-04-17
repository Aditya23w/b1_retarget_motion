#!/usr/bin/env python3
"""Inspect per-dof jitter in a retargeted motion pickle.

Usage:
    python inspect_motion_jitter.py <motion.pkl> <urdf> [--clip NAME] [--top N]

Reports, per actuated joint (URDF document order, matching motion_player):
    std(q), std(dq), std(ddq), max|dq|, max|ddq|, limit-saturation frac

Joints are sorted by std(ddq) so the most "jittery" dofs come first. The
waist_* joints should land near the top if the "floating stomach" theory
is right.
"""
from __future__ import annotations

import argparse
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


_MOVING = {'revolute', 'continuous', 'prismatic'}


def actuated_joints(urdf: Path):
    root = ET.parse(str(urdf)).getroot()
    names, lims = [], []
    for j in root.findall('joint'):
        if j.get('type') not in _MOVING:
            continue
        names.append(j.get('name'))
        lim = j.find('limit')
        lo = float(lim.get('lower', '-3.14')) if lim is not None else -np.pi
        hi = float(lim.get('upper', '3.14')) if lim is not None else np.pi
        lims.append((lo, hi))
    return names, np.asarray(lims, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('motion', type=Path)
    ap.add_argument('urdf', type=Path)
    ap.add_argument('--clip', default='')
    ap.add_argument('--top', type=int, default=10)
    args = ap.parse_args()

    with args.motion.open('rb') as f:
        clips = pickle.load(f)
    if not clips:
        raise SystemExit('no clips in pickle')
    name = args.clip or next(iter(clips))
    if name not in clips:
        raise SystemExit(f'clip {name!r} not in pickle; available: {list(clips)}')
    clip = clips[name]

    names, lims = actuated_joints(args.urdf)
    q = np.asarray(clip['dof_pos'], dtype=np.float64)       # (T, D)
    fps = float(clip.get('fps', 30.0))
    T, D = q.shape
    if D != len(names):
        raise SystemExit(f'dof mismatch: pkl has {D}, urdf has {len(names)}')

    dq = np.diff(q, axis=0) * fps                           # rad/s
    ddq = np.diff(q, n=2, axis=0) * (fps ** 2)              # rad/s^2
    eps = 1e-3
    sat = ((q <= lims[:, 0] + eps) | (q >= lims[:, 1] - eps)).mean(axis=0)

    root_trans = np.asarray(clip['root_trans'], dtype=np.float64)
    root_rot = np.asarray(clip['root_rot'], dtype=np.float64)
    d_trans = np.diff(root_trans, n=2, axis=0) * (fps ** 2)
    d_quat_flips = int(np.sum((root_rot[1:] * root_rot[:-1]).sum(axis=-1) < 0))

    print(f'clip={name}  frames={T}  fps={fps:.1f}  dofs={D}')
    print(f'root_trans accel max/std = {np.linalg.norm(d_trans, axis=-1).max():.2f} / '
          f'{np.linalg.norm(d_trans, axis=-1).std():.2f}  m/s^2')
    print(f'root_rot quat sign-flips between adjacent frames = {d_quat_flips}')
    print()
    print(f'{"joint":32s}  std_q    std_dq   std_ddq   max|dq|  max|ddq|  sat')
    order = np.argsort(-ddq.std(axis=0))
    for i in order[: args.top]:
        print(f'{names[i]:32s}  {q[:, i].std():.4f}  {dq[:, i].std():7.3f}  '
              f'{ddq[:, i].std():8.2f}  {np.abs(dq[:, i]).max():7.3f}  '
              f'{np.abs(ddq[:, i]).max():8.2f}  {sat[i]:.2f}')

    waist_idx = [i for i, n in enumerate(names) if 'waist' in n]
    if waist_idx:
        print()
        print('waist joints:')
        for i in waist_idx:
            print(f'  {names[i]:24s}  range=[{q[:, i].min():+.3f}, {q[:, i].max():+.3f}]  '
                  f'lim=[{lims[i, 0]:+.2f}, {lims[i, 1]:+.2f}]  '
                  f'sat={sat[i]:.2f}  std_ddq={ddq[:, i].std():.2f}')


if __name__ == '__main__':
    main()
