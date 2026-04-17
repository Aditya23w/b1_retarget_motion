"""Entry point: load AMASS .npz, pose SMPL, dispatch to a viewer.

    python -m human_motion_viz.cli \\
        --amass /path/to/clip_stageii.npz \\
        --backend {skeleton,mesh} \\
        [--gender neutral] [--fps 30] [--smpl-model-dir DIR] \\
        [--betas-from out/shape_tahiti.pkl] [--save out/human_viz/x.mp4]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from .amass_loader import load_amass_npz, resample_clip
from .smpl_pose import build_smpl_model, load_betas_override, pose_clip


def _load_defaults() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / 'configs' / 'default.yaml'
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    return {}


def _resolve_smpl_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    env = os.environ.get('SMPL')
    if env:
        return Path(env)
    raise SystemExit('--smpl-model-dir not given and $SMPL not set')


def _pick_backend(name: str | None) -> str:
    if name and name != 'auto':
        return name
    try:
        import open3d  # noqa: F401
        return 'mesh'
    except ImportError:
        return 'skeleton'


def main() -> None:
    defaults = _load_defaults()

    ap = argparse.ArgumentParser()
    ap.add_argument('--amass', required=True, type=Path,
                    help='AMASS stageii .npz file')
    ap.add_argument('--backend', default='auto',
                    choices=['auto', 'skeleton', 'mesh'])
    ap.add_argument('--smpl-model-dir', default=None,
                    help='folder containing SMPL_<GENDER>.pkl (or its parent)')
    ap.add_argument('--gender', default=None,
                    choices=['neutral', 'male', 'female'],
                    help='override the clip gender')
    ap.add_argument('--model-type', default=defaults.get('model_type', 'smpl'),
                    choices=['smpl', 'smplh', 'smplx'])
    ap.add_argument('--num-betas', type=int,
                    default=int(defaults.get('num_betas', 10)))
    ap.add_argument('--fps', type=float, default=float(defaults.get('fps', 30)))
    ap.add_argument('--betas-from', default=None, type=Path,
                    help='shape pickle whose betas should override the clip')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--save', default=None, type=Path,
                    help='(skeleton only) write mp4/gif instead of showing live')
    args = ap.parse_args()

    backend = _pick_backend(args.backend)
    smpl_dir = _resolve_smpl_dir(args.smpl_model_dir)

    clip = load_amass_npz(args.amass, num_betas=args.num_betas)
    gender = args.gender or clip.gender or defaults.get('gender', 'neutral')
    if args.fps and abs(args.fps - clip.fps) > 1e-3:
        clip = resample_clip(clip, args.fps)

    if args.betas_from is not None:
        betas = load_betas_override(args.betas_from, args.num_betas)
    else:
        betas = clip.betas

    print(f'[cli] clip={clip.name}  T={clip.pose_body.shape[0]}  fps={clip.fps}'
          f'  gender={gender}  betas[:3]={betas[:3].round(3).tolist()}')

    model = build_smpl_model(smpl_dir, gender=gender,
                             num_betas=args.num_betas, model_type=args.model_type)

    posed = pose_clip(model,
                      pose_body=clip.pose_body, root_orient=clip.root_orient,
                      trans=clip.trans, betas=betas, fps=clip.fps,
                      device=args.device)

    if backend == 'skeleton':
        from .viewers.skeleton_mpl import play_skeleton
        sk = defaults.get('skeleton', {})
        play_skeleton(posed.joints, fps=posed.fps, save=args.save,
                      bone_color=sk.get('bone_color', '#1f77b4'),
                      joint_color=sk.get('joint_color', '#d62728'),
                      point_size=float(sk.get('point_size', 30)),
                      line_width=float(sk.get('line_width', 2.0)),
                      title=clip.name)
    else:
        if args.save is not None:
            print('[cli] --save is ignored for the mesh backend (interactive only)')
        from .viewers.mesh_open3d import play_mesh
        m = defaults.get('mesh', {})
        play_mesh(posed.verts, posed.faces, fps=posed.fps,
                  surface_color=tuple(m.get('surface_color', [0.85, 0.75, 0.65])),
                  show_ground=bool(m.get('ground', True)),
                  ground_size=float(m.get('ground_size', 4.0)),
                  title=clip.name)


if __name__ == '__main__':
    main()
