"""Visualization tab.

Tree view over ``paths.out_dir``:

  - Top-level items are dataset folders (``out_dir/<name>/<name>.pkl``) and
    legacy single-clip pkls sitting directly in ``out_dir``.
  - Expanding a dataset folder lazily loads its pkl and lists clip keys
    as children. Selecting a child clip picks that clip for playback.
  - Selecting a dataset folder (no child) plays the first clip.
  - Selecting a top-level single-clip pkl plays the first clip in it.

Play spawns ``tahiti_b1_retarget.viz_mujoco`` in a separate process so a
renderer crash can't take the GUI with it.
"""
from __future__ import annotations

import os
import pickle
import signal
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QStandardItem, QStandardItemModel
from PyQt5.QtWidgets import (
    QHBoxLayout, QLabel, QPushButton, QTreeView, QVBoxLayout, QWidget,
)

from ..paths import WsPaths


# Item roles/types stashed on the model items so click handlers can tell
# dataset-node-with-clips from leaf-clip-in-dataset from flat-clip-pkl.
_ROLE_KIND = Qt.UserRole + 1
_ROLE_PKL = Qt.UserRole + 2
_ROLE_CLIP = Qt.UserRole + 3
_KIND_DATASET = 'dataset'
_KIND_CLIP = 'clip'
_KIND_FLAT = 'flat_pkl'


def _dataset_pkl_in(dirpath: Path) -> Optional[Path]:
    """A dataset folder is one that contains ``<dirname>.pkl``."""
    cand = dirpath / f'{dirpath.name}.pkl'
    return cand if cand.is_file() else None


class VizTab(QWidget):
    def __init__(self, paths: WsPaths, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.paths = paths
        self._proc: Optional[subprocess.Popen] = None
        self._poll = QTimer(self)
        self._poll.setInterval(500)
        self._poll.timeout.connect(self._check_proc)
        # caches: dataset_pkl_path -> tuple of clip names (loaded lazily)
        self._clip_cache: dict[str, Tuple[str, ...]] = {}
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        v = QVBoxLayout(self)

        hdr = QHBoxLayout()
        hdr.addWidget(QLabel(f'Retargeted pkls in {self.paths.out_dir}'))
        hdr.addStretch(1)
        self._refresh_btn = QPushButton('Refresh')
        self._refresh_btn.clicked.connect(self.refresh)
        hdr.addWidget(self._refresh_btn)
        v.addLayout(hdr)

        self._model = QStandardItemModel()
        self._model.setHorizontalHeaderLabels(['Dataset / clip'])
        self._tree = QTreeView()
        self._tree.setModel(self._model)
        self._tree.setUniformRowHeights(True)
        self._tree.expanded.connect(self._on_expand)
        self._tree.selectionModel().selectionChanged.connect(self._on_selection)
        v.addWidget(self._tree, 1)

        row = QHBoxLayout()
        self._play_btn = QPushButton('Play in MuJoCo')
        self._play_btn.setEnabled(False)
        self._play_btn.clicked.connect(self._on_play)
        row.addWidget(self._play_btn)

        self._stop_btn = QPushButton('Stop')
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop)
        row.addWidget(self._stop_btn)

        row.addStretch(1)
        self._status = QLabel('idle')
        row.addWidget(self._status)
        v.addLayout(row)

    # ----------------------------------------------------------------- data
    def refresh(self) -> None:
        self._model.removeRows(0, self._model.rowCount())
        self._clip_cache.clear()
        if not self.paths.out_dir.is_dir():
            return

        for entry in sorted(self.paths.out_dir.iterdir()):
            if entry.is_dir():
                pkl = _dataset_pkl_in(entry)
                if pkl is None:
                    continue
                it = QStandardItem(entry.name)
                it.setEditable(False)
                it.setData(_KIND_DATASET, _ROLE_KIND)
                it.setData(str(pkl), _ROLE_PKL)
                # placeholder child so the expansion arrow shows up; replaced
                # on first expand with the real clip list.
                it.appendRow(QStandardItem('(loading…)'))
                self._model.appendRow(it)
            elif entry.is_file() and entry.suffix == '.pkl':
                stem = entry.stem
                # skip shape pkl, raw/intermediate outputs from any stage
                if (stem.startswith('shape')
                        or stem.endswith('.raw')
                        or stem.endswith('.new')
                        or stem.endswith('.new.raw')):
                    continue
                it = QStandardItem(entry.name)
                it.setEditable(False)
                it.setData(_KIND_FLAT, _ROLE_KIND)
                it.setData(str(entry), _ROLE_PKL)
                self._model.appendRow(it)

    def _on_expand(self, index) -> None:
        item = self._model.itemFromIndex(index)
        if item is None or item.data(_ROLE_KIND) != _KIND_DATASET:
            return
        pkl = item.data(_ROLE_PKL)
        if pkl in self._clip_cache:
            return
        try:
            with open(pkl, 'rb') as f:
                data = pickle.load(f)
            names = tuple(data.keys())
        except Exception as exc:
            names = ()
            self._status.setText(f'failed to read {Path(pkl).name}: {exc}')
        self._clip_cache[pkl] = names

        # swap placeholder for real clip children
        item.removeRows(0, item.rowCount())
        for n in names:
            ch = QStandardItem(n)
            ch.setEditable(False)
            ch.setData(_KIND_CLIP, _ROLE_KIND)
            ch.setData(pkl, _ROLE_PKL)
            ch.setData(n, _ROLE_CLIP)
            item.appendRow(ch)
        if not names:
            ph = QStandardItem('(no clips)')
            ph.setEditable(False)
            ph.setSelectable(False)
            item.appendRow(ph)

    # ------------------------------------------------------------- selection
    def _current(self) -> Optional[Tuple[str, Optional[str]]]:
        """Return (pkl_path, clip_name_or_None) for current selection."""
        idxs = self._tree.selectionModel().selectedIndexes()
        if not idxs:
            return None
        item = self._model.itemFromIndex(idxs[0])
        if item is None:
            return None
        kind = item.data(_ROLE_KIND)
        if kind == _KIND_CLIP:
            return item.data(_ROLE_PKL), item.data(_ROLE_CLIP)
        if kind in (_KIND_DATASET, _KIND_FLAT):
            return item.data(_ROLE_PKL), None
        return None

    def _on_selection(self) -> None:
        self._play_btn.setEnabled(
            self._current() is not None and self._proc is None
        )

    def select_pkl(self, pkl_path: str) -> None:
        """Expose current pkl in the tree (called after a successful run)."""
        self.refresh()
        target = Path(pkl_path)
        # Match either a dataset folder (by containing pkl) or a flat pkl.
        for r in range(self._model.rowCount()):
            it = self._model.item(r)
            if Path(it.data(_ROLE_PKL)) == target:
                self._tree.setCurrentIndex(it.index())
                self._tree.scrollTo(it.index())
                return

    # --------------------------------------------------------------- player
    def _on_play(self) -> None:
        cur = self._current()
        if cur is None or self._proc is not None:
            return
        pkl, clip = cur
        if not self.paths.mjcf.is_file():
            self._status.setText(f'MJCF missing: {self.paths.mjcf}')
            return
        cmd = [
            sys.executable, '-m', 'tahiti_b1_retarget.viz_mujoco',
            '--mjcf', str(self.paths.mjcf),
            '--motion', pkl,
        ]
        if clip:
            cmd += ['--clip', clip]
        env = os.environ.copy()
        self._proc = subprocess.Popen(cmd, env=env, start_new_session=True)
        label = f'{Path(pkl).name}'
        if clip:
            label += f' :: {clip}'
        self._status.setText(f'playing (pid={self._proc.pid}): {label}')
        self._play_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._poll.start()

    def _on_stop(self) -> None:
        if self._proc is None:
            return
        try:
            os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self._proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        self._finalize_proc()

    def _check_proc(self) -> None:
        if self._proc is None:
            self._poll.stop()
            return
        if self._proc.poll() is not None:
            self._finalize_proc()

    def _finalize_proc(self) -> None:
        code = self._proc.poll() if self._proc else None
        self._proc = None
        self._poll.stop()
        self._stop_btn.setEnabled(False)
        self._play_btn.setEnabled(self._current() is not None)
        self._status.setText(f'idle (last exit={code})' if code is not None else 'idle')
