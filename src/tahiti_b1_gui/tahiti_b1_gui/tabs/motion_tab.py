"""Motion Selection tab.

Left: QTreeView rooted at ``paths.amass_root``. The user can select either
a single ``.npz`` (single-clip retarget) or a directory (dataset batch
retarget — every clip under it is processed into one dataset pkl).

Right: action buttons (Shape Fit / Retarget), progress bar, status log.

When a folder is selected and contains ``.npz`` files (recursively), the
retarget button switches to dataset mode with a determinate progress bar
driven by tqdm output from the pipeline subprocesses. Resume mode (on by
default) skips clips that are already keys in the existing dataset pkl.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QDir, QModelIndex, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox, QFileSystemModel, QHBoxLayout, QLabel, QProgressBar,
    QPushButton, QSplitter, QTextEdit, QTreeView, QVBoxLayout, QWidget,
)

from ..paths import WsPaths
from ..workers import DatasetRetargetWorker, RetargetWorker, ShapeFitWorker


class MotionTab(QWidget):
    # single-clip: (motion_pkl, eval_yaml)
    retarget_done = pyqtSignal(str, str)
    # dataset batch: (dataset_pkl, eval_yaml)
    dataset_done = pyqtSignal(str, str)
    shape_fit_done = pyqtSignal(str)

    def __init__(self, paths: WsPaths, device: str = 'cuda',
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.paths = paths
        self.device = device
        self._worker = None
        self._build_ui()
        self._refresh_shape_button()
        self._refresh_retarget_button()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Horizontal, self)

        # --- left: file tree -------------------------------------------------
        self._fs = QFileSystemModel(self)
        self._fs.setFilter(QDir.AllDirs | QDir.Files | QDir.NoDotAndDotDot)
        self._fs.setNameFilters(['*.npz'])
        self._fs.setNameFilterDisables(False)
        root = str(self.paths.amass_root)
        self._fs.setRootPath(root)

        self._tree = QTreeView()
        self._tree.setModel(self._fs)
        self._tree.setRootIndex(self._fs.index(root))
        self._tree.setColumnWidth(0, 320)
        for c in (1, 2, 3):
            self._tree.hideColumn(c)
        self._tree.selectionModel().selectionChanged.connect(self._on_selection)
        splitter.addWidget(self._tree)

        # --- right: actions + log --------------------------------------------
        right = QWidget()
        rv = QVBoxLayout(right)

        self._path_lbl = QLabel('Selected: (none)')
        self._path_lbl.setWordWrap(True)
        rv.addWidget(self._path_lbl)

        row = QHBoxLayout()
        self._shape_btn = QPushButton('Run Shape Fit')
        self._shape_btn.clicked.connect(self._on_shape_fit)
        row.addWidget(self._shape_btn)

        self._retarget_btn = QPushButton('Retarget Selected')
        self._retarget_btn.setEnabled(False)
        self._retarget_btn.clicked.connect(self._on_retarget)
        row.addWidget(self._retarget_btn)
        rv.addLayout(row)

        opts = QHBoxLayout()
        self._resume_cb = QCheckBox('Resume (skip clips already in dataset pkl)')
        self._resume_cb.setChecked(True)
        opts.addWidget(self._resume_cb)
        opts.addStretch(1)
        rv.addLayout(opts)

        self._stage_lbl = QLabel('stage: idle')
        rv.addWidget(self._stage_lbl)

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setVisible(False)
        rv.addWidget(self._progress)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setPlaceholderText('Pipeline log will appear here.')
        rv.addWidget(self._log, 1)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

    # ---------------------------------------------------------------- state
    def _selected_path(self) -> Optional[Path]:
        idx: QModelIndex = self._tree.currentIndex()
        if not idx.isValid():
            return None
        return Path(self._fs.filePath(idx))

    def _selection_info(self):
        """Return (kind, path, count).

        kind: 'none' | 'file' | 'folder'
        count: 1 for 'file', number of .npz under folder for 'folder'.
        """
        p = self._selected_path()
        if p is None:
            return 'none', None, 0
        if p.is_file() and p.suffix == '.npz':
            return 'file', p, 1
        if p.is_dir():
            npzs = list(p.rglob('*.npz'))
            return 'folder', p, len(npzs)
        return 'none', None, 0

    def _refresh_shape_button(self) -> None:
        exists = self.paths.shape_pkl.is_file()
        if exists:
            self._shape_btn.setText('Shape Fit (pkl exists)')
            self._shape_btn.setStyleSheet('')
        else:
            self._shape_btn.setText('Run Shape Fit  [required]')
            self._shape_btn.setStyleSheet('font-weight: bold; color: #c0392b;')

    def _refresh_retarget_button(self) -> None:
        busy = self._worker is not None
        kind, path, n = self._selection_info()
        shape_ok = self.paths.shape_pkl.is_file()

        if busy:
            self._retarget_btn.setEnabled(False)
            return

        if kind == 'file':
            self._retarget_btn.setText('Retarget Selected Clip')
            self._retarget_btn.setEnabled(shape_ok)
        elif kind == 'folder' and n > 0:
            name = self.paths.dataset_name_for_folder(path)
            self._retarget_btn.setText(
                f'Retarget Dataset  [{name}: {n} clips]'
            )
            self._retarget_btn.setEnabled(shape_ok)
        else:
            self._retarget_btn.setText('Retarget Selected')
            self._retarget_btn.setEnabled(False)

    def _on_selection(self, *_args) -> None:
        kind, p, n = self._selection_info()
        if kind == 'file':
            self._path_lbl.setText(f'Selected clip: {p}')
        elif kind == 'folder':
            self._path_lbl.setText(
                f'Selected folder: {p}  ({n} .npz under it)'
            )
        else:
            self._path_lbl.setText('Selected: (none)')
        self._refresh_retarget_button()

    # ------------------------------------------------------------- workers
    def _set_busy(self, busy: bool, stage: str = 'idle',
                  determinate: bool = False) -> None:
        self._progress.setVisible(busy)
        if busy and determinate:
            self._progress.setRange(0, 100)
            self._progress.setValue(0)
        elif busy:
            self._progress.setRange(0, 0)  # indeterminate
        self._stage_lbl.setText(f'stage: {stage}')
        self._shape_btn.setEnabled(not busy)
        self._tree.setEnabled(not busy)
        self._resume_cb.setEnabled(not busy)
        self._refresh_retarget_button()

    def _append_log(self, line: str) -> None:
        self._log.append(line.rstrip())

    def _on_progress(self, cur: int, tot: int) -> None:
        if tot <= 0:
            return
        self._progress.setRange(0, tot)
        self._progress.setValue(cur)

    # --- shape fit --------------------------------------------------------
    def _on_shape_fit(self) -> None:
        if self._worker is not None:
            return
        self._log.clear()
        self._set_busy(True, 'shape_fit', determinate=False)
        w = ShapeFitWorker(
            self.paths.urdf, self.paths.config, self.paths.smpl_dir,
            self.paths.shape_pkl, gender='neutral', device='cpu',
        )
        w.log.connect(self._append_log)
        w.stage.connect(lambda s: self._stage_lbl.setText(f'stage: {s}'))
        w.failed.connect(self._on_worker_failed)
        w.finished_ok.connect(self._on_shape_fit_ok)
        w.finished.connect(self._on_worker_done)
        self._worker = w
        w.start()

    def _on_shape_fit_ok(self, out_pkl: str) -> None:
        self._append_log(f'Shape fit complete: {out_pkl}')
        self.shape_fit_done.emit(out_pkl)

    # --- retarget (dispatches to single-clip or dataset) ------------------
    def _on_retarget(self) -> None:
        if self._worker is not None:
            return
        kind, path, n = self._selection_info()
        if kind == 'file':
            self._start_single(path)
        elif kind == 'folder' and n > 0:
            self._start_dataset(path)

    def _start_single(self, clip: Path) -> None:
        out_pkl = self.paths.clip_out_pkl(clip)
        eval_yaml = self.paths.clip_eval_yaml(out_pkl)
        self._log.clear()
        self._set_busy(True, 'fit_motion', determinate=False)
        w = RetargetWorker(
            self.paths.urdf, self.paths.config, self.paths.shape_pkl,
            self.paths.smpl_dir, clip, out_pkl, eval_yaml,
            device=self.device,
        )
        w.log.connect(self._append_log)
        w.stage.connect(lambda s: self._stage_lbl.setText(f'stage: {s}'))
        w.failed.connect(self._on_worker_failed)
        w.finished_ok.connect(self._on_single_ok)
        w.finished.connect(self._on_worker_done)
        self._worker = w
        w.start()

    def _on_single_ok(self, payload) -> None:
        motion_pkl, eval_yaml = payload
        self._append_log(
            f'Retarget complete:\n  motion: {motion_pkl}\n  eval:   {eval_yaml}'
        )
        self.retarget_done.emit(motion_pkl, eval_yaml)

    def _start_dataset(self, folder: Path) -> None:
        name = self.paths.dataset_name_for_folder(folder)
        ds_dir = self.paths.dataset_dir(name)
        self._log.clear()
        self._append_log(f'=== dataset batch: {name} ===')
        self._set_busy(True, 'enumerate', determinate=True)
        w = DatasetRetargetWorker(
            self.paths.urdf, self.paths.config, self.paths.shape_pkl,
            self.paths.smpl_dir, folder, ds_dir, name,
            device=self.device, batch_clips=8,
            resume=self._resume_cb.isChecked(),
        )
        w.log.connect(self._append_log)
        w.stage.connect(self._on_dataset_stage)
        w.progress.connect(self._on_progress)
        w.failed.connect(self._on_worker_failed)
        w.finished_ok.connect(self._on_dataset_ok)
        w.finished.connect(self._on_worker_done)
        self._worker = w
        w.start()

    def _on_dataset_stage(self, s: str) -> None:
        self._stage_lbl.setText(f'stage: {s}')
        # Between stages we briefly drop back to indeterminate since the
        # next stage's tqdm "total" hasn't arrived yet.
        if s in ('postprocess', 'merge', 'evaluate', 'enumerate'):
            self._progress.setRange(0, 0)

    def _on_dataset_ok(self, payload) -> None:
        dataset_pkl, eval_yaml = payload
        self._append_log(
            f'Dataset done:\n  pkl:  {dataset_pkl}\n  eval: {eval_yaml}'
        )
        self.dataset_done.emit(dataset_pkl, eval_yaml)

    # --- shared finish path ----------------------------------------------
    def _on_worker_failed(self, msg: str) -> None:
        self._append_log('--- worker failed ---')
        self._append_log(msg)

    def _on_worker_done(self) -> None:
        self._worker = None
        self._set_busy(False, 'idle', determinate=False)
        self._refresh_shape_button()
