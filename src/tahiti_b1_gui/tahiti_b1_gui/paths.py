"""Workspace path resolution for the Tahiti GUI.

Resolves URDF / config / SMPL / AMASS / OUT / MJCF / shape-pkl relative to
the ROS 2 workspace root (the parent of `src/`). Accepts either an
explicit workspace path or falls back to cwd, climbing until it finds
`src/tahiti_b1_retarget/`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def _find_workspace_root(start: Path) -> Path:
    p = start.resolve()
    for cand in (p, *p.parents):
        if (cand / 'src' / 'tahiti_b1_retarget').is_dir():
            return cand
    raise FileNotFoundError(
        f'No tahiti_b1 workspace found from {start} upward '
        f'(expected src/tahiti_b1_retarget/ to exist).'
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
    shape_pkl: Path

    @classmethod
    def discover(cls, start: Path | None = None) -> 'WsPaths':
        root = _find_workspace_root(start or Path.cwd())
        return cls(
            root=root,
            urdf=root / 'src/tahiti_b1_description/urdf/tahiti_b1.urdf',
            config=root / 'src/tahiti_b1_retarget/configs/tahiti_keypoints.yaml',
            smpl_dir=root / 'src/data/smpl',
            amass_root=root / 'src/data/AMASS',
            out_dir=root / 'src/data/tahiti_b1',
            mjcf=root / 'src/tahiti_b1_retarget/assets/tahiti_b1.xml',
            shape_pkl=root / 'src/data/tahiti_b1/shape_tahiti.pkl',
        )

    def clip_out_pkl(self, clip_npz: Path) -> Path:
        """Per-clip output pkl, named after the .npz stem."""
        return self.out_dir / f'{clip_npz.stem}.pkl'

    def clip_eval_yaml(self, clip_out_pkl: Path) -> Path:
        return clip_out_pkl.with_suffix('.eval.yaml')

    # ---------------------------------------------------------------- dataset
    # A "dataset" is one AMASS subdirectory the user picks (e.g. ACCAD, CMU).
    # All clips under it end up in one dict-keyed pickle at:
    #     out_dir/<name>/<name>.pkl  (+ .raw.pkl, .eval.yaml, .report.yaml)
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
        """Per-run output of fit_motion (only clips processed this run)."""
        return self.dataset_dir(name) / f'{name}.new.raw.pkl'

    def dataset_new_pkl(self, name: str) -> Path:
        """Post-processed version of the new clips from this run."""
        return self.dataset_dir(name) / f'{name}.new.pkl'

    def dataset_eval_yaml(self, name: str) -> Path:
        return self.dataset_dir(name) / f'{name}.eval.yaml'
