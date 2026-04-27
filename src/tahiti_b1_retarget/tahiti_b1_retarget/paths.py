"""Workspace path resolution for the Tahiti B1 retargeter.

Resolves URDF / config / SMPL / AMASS / OUT / MJCF / shape-pkl relative to
the ROS 2 workspace root (the parent of `src/`).

Resolution order:
  1. ``$TAHITI_WS`` environment variable, if set.
  2. Walk up from the caller's CWD looking for ``src/tahiti_b1_retarget/``.
  3. Walk up from this file's location (works when the package is
     installed editable with ``pip install -e``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _walk_up_for_marker(start: Path) -> Path | None:
    p = start.resolve()
    for cand in (p, *p.parents):
        if (cand / 'src' / 'tahiti_b1_retarget').is_dir():
            return cand
    return None


def _find_workspace_root(start: Path | None = None) -> Path:
    env = os.environ.get('TAHITI_WS')
    if env:
        root = Path(env).expanduser().resolve()
        if (root / 'src' / 'tahiti_b1_retarget').is_dir():
            return root
        raise FileNotFoundError(
            f'TAHITI_WS={env!r} does not contain src/tahiti_b1_retarget/'
        )

    for base in (start or Path.cwd(), Path(__file__)):
        root = _walk_up_for_marker(base)
        if root is not None:
            return root

    raise FileNotFoundError(
        'No tahiti_b1 workspace found from CWD or package install path. '
        'Set $TAHITI_WS to the workspace root.'
    )


@dataclass(frozen=True)
class WsPaths:
    root: Path
    urdf: Path
    config: Path
    smpl_dir: Path
    amass_root: Path
    out_dir: Path
    mjcf: Path
    meshes: Path
    shape_pkl: Path

    @classmethod
    def discover(cls, start: Path | None = None) -> 'WsPaths':
        root = _find_workspace_root(start)
        return cls(
            root=root,
            urdf=root / 'src/tahiti_b1_description/urdf/tahiti_b1.urdf',
            config=root / 'src/tahiti_b1_retarget/configs/tahiti_keypoints.yaml',
            smpl_dir=root / 'src/data/smpl',
            amass_root=root / 'src/data/AMASS',
            out_dir=root / 'src/data/tahiti_b1',
            mjcf=root / 'src/tahiti_b1_retarget/assets/tahiti_b1.xml',
            meshes=root / 'src/tahiti_b1_description/meshes',
            shape_pkl=root / 'src/data/tahiti_b1/shape_tahiti.pkl',
        )

    @classmethod
    def try_discover(cls, start: Path | None = None) -> 'WsPaths | None':
        """Same as :meth:`discover` but returns ``None`` instead of raising.

        Useful for argparse defaults: callers can still pass paths
        explicitly even when running outside a workspace.
        """
        try:
            return cls.discover(start)
        except FileNotFoundError:
            return None

    # ----------------------------------------------------------- single clip
    def clip_out_pkl(self, clip_npz: Path) -> Path:
        return self.out_dir / f'{clip_npz.stem}.pkl'

    def clip_eval_yaml(self, clip_out_pkl: Path) -> Path:
        return clip_out_pkl.with_suffix('.eval.yaml')

    # ---------------------------------------------------------------- dataset
    @staticmethod
    def dataset_name_for_folder(folder: Path) -> str:
        return folder.name

    def dataset_dir(self, name: str) -> Path:
        return self.out_dir / name

    def dataset_pkl(self, name: str) -> Path:
        return self.dataset_dir(name) / f'{name}.pkl'

    def dataset_raw_pkl(self, name: str) -> Path:
        return self.dataset_dir(name) / f'{name}.raw.pkl'

    def dataset_new_raw_pkl(self, name: str) -> Path:
        return self.dataset_dir(name) / f'{name}.new.raw.pkl'

    def dataset_new_pkl(self, name: str) -> Path:
        return self.dataset_dir(name) / f'{name}.new.pkl'

    def dataset_eval_yaml(self, name: str) -> Path:
        return self.dataset_dir(name) / f'{name}.eval.yaml'
