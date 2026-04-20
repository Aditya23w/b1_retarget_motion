"""Evaluation tab.

Consumes the YAML report produced by ``tahiti_b1_retarget.evaluate``.

Modes:
  - **Single-clip** yaml (per-clip pkl): summary table + per-keypoint plot
    for that clip. The old clip-picker behaviour.
  - **Dataset** yaml (batch run): dataset-level summary
    (mean/median/p95 RMSE, pass-rates), a sortable per-clip table with
    multi-select + **Remove from dataset**, a threshold slider that
    previews how many clips would be dropped and commits via the same
    prune path, plus a per-keypoint plot for the currently-highlighted
    clip.

The "dataset" view is triggered by loading a yaml that either reports
many clips or points at a dataset pkl inside a dataset folder. Pruning
edits the source pkl in place and re-runs ``evaluate`` to refresh the
yaml.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressBar, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ..paths import WsPaths
from ..workers import EvalWorker


def _dataset_pkl_for_yaml(yaml_path: Path, report: dict) -> Optional[Path]:
    """Infer which pkl the yaml was built against.

    We prefer the ``motion_pkl`` field the CLI writes; otherwise we guess
    from the yaml's sibling pkl (dataset yamls live next to ``<name>.pkl``).
    Returns None if nothing matches so the caller can disable pruning.
    """
    cand = report.get('motion_pkl') if isinstance(report, dict) else None
    if cand:
        p = Path(cand)
        if p.is_file():
            return p
    # sibling-fallback: <dir>/<stem_without_.eval>.pkl
    stem = yaml_path.stem
    if stem.endswith('.eval'):
        stem = stem[: -len('.eval')]
    sibling = yaml_path.with_name(stem + '.pkl')
    return sibling if sibling.is_file() else None


class EvalTab(QWidget):
    def __init__(self, paths: WsPaths, device: str = 'cuda',
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.paths = paths
        self.device = device
        self._report: Optional[dict] = None
        self._yaml_path: Optional[Path] = None
        self._motion_pkl: Optional[Path] = None
        self._worker = None
        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        v = QVBoxLayout(self)

        hdr = QHBoxLayout()
        self._open_btn = QPushButton('Open YAML…')
        self._open_btn.clicked.connect(self._on_open_yaml)
        hdr.addWidget(self._open_btn)
        self._reload_btn = QPushButton('Reload')
        self._reload_btn.clicked.connect(self._reload_current_yaml)
        hdr.addWidget(self._reload_btn)
        self._reeval_btn = QPushButton('Re-evaluate pkl')
        self._reeval_btn.clicked.connect(self._on_reeval)
        hdr.addWidget(self._reeval_btn)
        hdr.addStretch(1)
        v.addLayout(hdr)

        self._path_lbl = QLabel('YAML: (none)')
        self._path_lbl.setWordWrap(True)
        v.addWidget(self._path_lbl)

        # Tabs inside the eval tab for the two views
        self._inner = QTabWidget()
        self._inner.addTab(self._build_summary_page(), 'Summary')
        self._inner.addTab(self._build_clip_page(), 'Clip drill-down')
        self._inner.addTab(self._build_prune_page(), 'Prune')
        v.addWidget(self._inner, 1)

        self._status = QLabel('')
        v.addWidget(self._status)

    # -- summary page
    def _build_summary_page(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        self._summary = QTableWidget(0, 2)
        self._summary.setHorizontalHeaderLabels(['metric', 'value'])
        self._summary.horizontalHeader().setStretchLastSection(True)
        self._summary.verticalHeader().setVisible(False)
        v.addWidget(QLabel('Dataset / clip summary'))
        v.addWidget(self._summary)

        self._worst_tbl = QTableWidget(0, 2)
        self._worst_tbl.setHorizontalHeaderLabels(['clip', 'RMSE (mm)'])
        self._worst_tbl.horizontalHeader().setStretchLastSection(True)
        self._worst_tbl.verticalHeader().setVisible(False)
        v.addWidget(QLabel('Worst clips'))
        v.addWidget(self._worst_tbl)
        return w

    # -- clip drill-down page
    def _build_clip_page(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        hdr = QHBoxLayout()
        hdr.addWidget(QLabel('Clip:'))
        self._clip_box = QComboBox()
        self._clip_box.currentIndexChanged.connect(self._on_clip_changed)
        hdr.addWidget(self._clip_box, 1)
        v.addLayout(hdr)

        split = QSplitter(Qt.Vertical)

        top = QWidget()
        tv = QVBoxLayout(top)
        self._clip_summary = QTableWidget(0, 2)
        self._clip_summary.setHorizontalHeaderLabels(['metric', 'value'])
        self._clip_summary.horizontalHeader().setStretchLastSection(True)
        self._clip_summary.verticalHeader().setVisible(False)
        tv.addWidget(QLabel('Per-clip summary'))
        tv.addWidget(self._clip_summary)

        self._per_kp = QTableWidget(0, 2)
        self._per_kp.setHorizontalHeaderLabels(['keypoint', 'RMSE (mm)'])
        self._per_kp.horizontalHeader().setStretchLastSection(True)
        self._per_kp.verticalHeader().setVisible(False)
        tv.addWidget(QLabel('Per-keypoint'))
        tv.addWidget(self._per_kp)
        split.addWidget(top)

        self._fig = Figure(figsize=(6, 3), tight_layout=True)
        self._canvas = FigureCanvas(self._fig)
        split.addWidget(self._canvas)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        v.addWidget(split, 1)
        return w

    # -- prune page
    def _build_prune_page(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        thr_box = QGroupBox('Threshold prune')
        th = QHBoxLayout(thr_box)
        th.addWidget(QLabel('drop clips with RMSE >'))
        self._thr_spin = QDoubleSpinBox()
        self._thr_spin.setRange(0.0, 10_000.0)
        self._thr_spin.setValue(80.0)
        self._thr_spin.setSuffix(' mm')
        self._thr_spin.valueChanged.connect(self._refresh_threshold_preview)
        th.addWidget(self._thr_spin)
        self._thr_preview = QLabel('preview: (no yaml)')
        th.addWidget(self._thr_preview, 1)
        self._thr_commit = QPushButton('Drop these clips')
        self._thr_commit.clicked.connect(self._on_threshold_commit)
        th.addWidget(self._thr_commit)
        v.addWidget(thr_box)

        v.addWidget(QLabel(
            'Per-clip table — multi-select rows and press Remove to drop.'
        ))
        self._prune_tbl = QTableWidget(0, 2)
        self._prune_tbl.setHorizontalHeaderLabels(['clip', 'RMSE (mm)'])
        self._prune_tbl.horizontalHeader().setStretchLastSection(True)
        self._prune_tbl.verticalHeader().setVisible(False)
        self._prune_tbl.setSortingEnabled(True)
        self._prune_tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._prune_tbl.setSelectionMode(QAbstractItemView.ExtendedSelection)
        v.addWidget(self._prune_tbl, 1)

        row = QHBoxLayout()
        self._prune_btn = QPushButton('Remove selected from dataset')
        self._prune_btn.clicked.connect(self._on_remove_selected)
        row.addWidget(self._prune_btn)
        row.addStretch(1)
        self._prune_progress = QProgressBar()
        self._prune_progress.setVisible(False)
        row.addWidget(self._prune_progress)
        v.addLayout(row)
        return w

    # -------------------------------------------------------------- loaders
    def load_yaml(self, yaml_path: str) -> None:
        path = Path(yaml_path)
        if not path.is_file():
            self._status.setText(f'(missing) {path}')
            return
        self._yaml_path = path
        self._path_lbl.setText(f'YAML: {path}')
        with open(path, 'r') as f:
            self._report = yaml.safe_load(f) or {}
        self._motion_pkl = _dataset_pkl_for_yaml(path, self._report)

        clips = self._report.get('clips', {}) or {}
        self._render_summary()
        self._render_prune_table()
        self._refresh_threshold_preview()
        self._clip_box.blockSignals(True)
        self._clip_box.clear()
        for name in clips.keys():
            self._clip_box.addItem(name)
        self._clip_box.blockSignals(False)
        if clips:
            self._clip_box.setCurrentIndex(0)
            self._render_clip(next(iter(clips.keys())))
        else:
            self._clear_clip_view()
        self._status.setText(f'loaded {len(clips)} clips from {path.name}')
        # pruning / re-eval only make sense with a discoverable pkl
        self._prune_btn.setEnabled(self._motion_pkl is not None)
        self._thr_commit.setEnabled(self._motion_pkl is not None)

    def _reload_current_yaml(self) -> None:
        if self._yaml_path is not None:
            self.load_yaml(str(self._yaml_path))

    def _on_open_yaml(self) -> None:
        start = str(self.paths.out_dir)
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open evaluation YAML', start, 'YAML (*.yaml *.yml)')
        if path:
            self.load_yaml(path)

    # ------------------------------------------------------------- rendering
    def _render_summary(self) -> None:
        self._summary.setRowCount(0)
        self._worst_tbl.setRowCount(0)
        if not self._report:
            return
        summary = self._report.get('summary') or {}
        clips = self._report.get('clips') or {}
        rows = [('total clips', f'{summary.get("total_clips", len(clips))}')]
        rmse = summary.get('rmse_mm') or {}
        for key in ('mean', 'median', 'p95', 'max'):
            if key in rmse:
                rows.append((f'RMSE {key} (mm)', f'{float(rmse[key]):.2f}'))
        for k in ('pass_rmse_50mm', 'pass_rmse_80mm'):
            if k in summary:
                rows.append((k, f'{summary[k]} / {summary.get("total_clips", "?")}'))
        sm = summary.get('sat_max_pct') or {}
        if sm:
            rows.append(('joint sat mean (%)', f'{sm.get("mean", 0.0):.2f}'))
            rows.append(('joint sat max (%)', f'{sm.get("max", 0.0):.2f}'))
        am = summary.get('root_accel_max_m_s2') or {}
        if am:
            rows.append(('root accel mean (m/s^2)', f'{am.get("mean", 0.0):.2f}'))
            rows.append(('root accel max (m/s^2)', f'{am.get("max", 0.0):.2f}'))

        self._summary.setRowCount(len(rows))
        for i, (k, val) in enumerate(rows):
            self._summary.setItem(i, 0, QTableWidgetItem(k))
            self._summary.setItem(i, 1, QTableWidgetItem(val))

        worst = summary.get('worst_clips') or []
        self._worst_tbl.setRowCount(len(worst))
        for i, w in enumerate(worst):
            self._worst_tbl.setItem(i, 0, QTableWidgetItem(str(w.get('name', ''))))
            self._worst_tbl.setItem(
                i, 1, QTableWidgetItem(f'{float(w.get("rmse_mm", 0.0)):.2f}')
            )

    def _render_prune_table(self) -> None:
        clips = (self._report or {}).get('clips') or {}
        self._prune_tbl.setSortingEnabled(False)
        self._prune_tbl.setRowCount(len(clips))
        for i, (name, rep) in enumerate(clips.items()):
            rmse = float(rep.get('overall_rmse_mm', 0.0))
            item_name = QTableWidgetItem(name)
            item_rmse = QTableWidgetItem()
            item_rmse.setData(Qt.DisplayRole, float(f'{rmse:.2f}'))
            self._prune_tbl.setItem(i, 0, item_name)
            self._prune_tbl.setItem(i, 1, item_rmse)
        self._prune_tbl.setSortingEnabled(True)
        self._prune_tbl.sortItems(1, Qt.DescendingOrder)
        self._prune_tbl.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents)

    def _clear_clip_view(self) -> None:
        self._clip_summary.setRowCount(0)
        self._per_kp.setRowCount(0)
        self._fig.clf()
        self._canvas.draw_idle()

    def _on_clip_changed(self, _idx: int) -> None:
        name = self._clip_box.currentText()
        if name:
            self._render_clip(name)

    def _render_clip(self, clip_name: str) -> None:
        if not self._report:
            return
        clip = (self._report.get('clips') or {}).get(clip_name)
        if not clip:
            self._clear_clip_view()
            return
        pf = clip.get('per_frame_rmse_mm', {})
        ra = clip.get('root_accel_m_s2', {})
        rows = [
            ('frames', f'{clip.get("frames", "?")}'),
            ('fps', f'{clip.get("fps", "?")}'),
            ('overall RMSE (mm)', f'{clip.get("overall_rmse_mm", 0.0):.2f}'),
            ('MPJPE (mm)', f'{clip.get("mpjpe_mm", 0.0):.2f}'),
            ('per-frame RMSE p50 (mm)', f'{pf.get("p50", 0.0):.2f}'),
            ('per-frame RMSE p95 (mm)', f'{pf.get("p95", 0.0):.2f}'),
            ('per-frame RMSE max (mm)', f'{pf.get("max", 0.0):.2f}'),
            ('joint sat max (%)', f'{clip.get("joint_limit_saturation_max_pct", 0.0):.2f}'),
            ('root accel mean (m/s^2)', f'{ra.get("mean", 0.0):.2f}'),
            ('root accel max (m/s^2)', f'{ra.get("max", 0.0):.2f}'),
        ]
        for chain, val in (clip.get('per_chain_rmse_mm') or {}).items():
            rows.append((f'chain RMSE {chain} (mm)', f'{val:.2f}'))
        self._clip_summary.setRowCount(len(rows))
        for i, (k, val) in enumerate(rows):
            self._clip_summary.setItem(i, 0, QTableWidgetItem(k))
            self._clip_summary.setItem(i, 1, QTableWidgetItem(val))

        per_kp = clip.get('per_keypoint_rmse_mm') or {}
        self._per_kp.setRowCount(len(per_kp))
        for i, (name, val) in enumerate(per_kp.items()):
            self._per_kp.setItem(i, 0, QTableWidgetItem(name))
            self._per_kp.setItem(i, 1, QTableWidgetItem(f'{float(val):.2f}'))

        self._fig.clf()
        if per_kp:
            ax = self._fig.add_subplot(111)
            names = list(per_kp.keys())
            vals = [float(per_kp[n]) for n in names]
            x = np.arange(len(names))
            ax.bar(x, vals, color='#2980b9')
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=60, ha='right', fontsize=8)
            ax.set_ylabel('RMSE (mm)')
            ax.set_title(f'Per-keypoint RMSE — {clip_name}')
            ax.grid(axis='y', alpha=0.3)
        self._canvas.draw_idle()

    # ------------------------------------------------------------ threshold
    def _clips_over_threshold(self, thr_mm: float) -> List[str]:
        clips = (self._report or {}).get('clips') or {}
        return [
            n for n, rep in clips.items()
            if float(rep.get('overall_rmse_mm', 0.0)) > thr_mm
        ]

    def _refresh_threshold_preview(self) -> None:
        if not self._report:
            self._thr_preview.setText('preview: (no yaml)')
            return
        thr = self._thr_spin.value()
        over = self._clips_over_threshold(thr)
        tot = len((self._report or {}).get('clips') or {})
        self._thr_preview.setText(
            f'preview: would drop {len(over)} of {tot} clips'
        )

    def _on_threshold_commit(self) -> None:
        thr = self._thr_spin.value()
        names = self._clips_over_threshold(thr)
        if not names:
            QMessageBox.information(
                self, 'Nothing to drop',
                f'No clips with RMSE > {thr:.2f} mm.')
            return
        ok = QMessageBox.question(
            self, 'Confirm prune',
            f'Drop {len(names)} clips from {self._motion_pkl.name} '
            f'(RMSE > {thr:.2f} mm)?',
        )
        if ok != QMessageBox.Yes:
            return
        self._apply_prune(names)

    # ------------------------------------------------------------------ prune
    def _selected_prune_clips(self) -> List[str]:
        rows = sorted({idx.row() for idx in self._prune_tbl.selectedIndexes()})
        return [self._prune_tbl.item(r, 0).text() for r in rows]

    def _on_remove_selected(self) -> None:
        names = self._selected_prune_clips()
        if not names:
            QMessageBox.information(self, 'No selection',
                                    'Select one or more rows first.')
            return
        ok = QMessageBox.question(
            self, 'Confirm remove',
            f'Remove {len(names)} clips from {self._motion_pkl.name}?',
        )
        if ok != QMessageBox.Yes:
            return
        self._apply_prune(names)

    def _apply_prune(self, names: List[str]) -> None:
        if self._motion_pkl is None or not self._motion_pkl.is_file():
            QMessageBox.warning(self, 'No pkl', 'Cannot locate source pkl.')
            return
        try:
            with open(self._motion_pkl, 'rb') as f:
                data: Dict[str, dict] = pickle.load(f)
        except Exception as exc:
            QMessageBox.critical(self, 'Read failed', f'{exc}')
            return

        removed = 0
        for n in names:
            if n in data:
                del data[n]
                removed += 1
        if removed == 0:
            QMessageBox.information(self, 'Nothing removed',
                                    'Selected clips were not in the pkl.')
            return
        try:
            with open(self._motion_pkl, 'wb') as f:
                pickle.dump(data, f)
        except Exception as exc:
            QMessageBox.critical(self, 'Write failed', f'{exc}')
            return
        self._status.setText(
            f'removed {removed} clips, {len(data)} remain — re-evaluating...'
        )
        self._run_reevaluate(self._motion_pkl)

    # --------------------------------------------------------------- re-eval
    def _on_reeval(self) -> None:
        if self._worker is not None:
            return
        start = (str(self._motion_pkl.parent)
                 if self._motion_pkl is not None else str(self.paths.out_dir))
        pkl_str, _ = QFileDialog.getOpenFileName(
            self, 'Select motion pkl', start, 'Pickle (*.pkl)')
        if not pkl_str:
            return
        self._run_reevaluate(Path(pkl_str))

    def _run_reevaluate(self, pkl: Path) -> None:
        if not self.paths.shape_pkl.is_file():
            QMessageBox.warning(self, 'Shape missing',
                                'Run shape fit first (Motion tab).')
            return
        # Eval yaml next to the pkl
        eval_yaml = pkl.with_name(pkl.stem + '.eval.yaml')
        self._status.setText(f'evaluating {pkl.name}...')
        self._reeval_btn.setEnabled(False)
        self._prune_btn.setEnabled(False)
        self._thr_commit.setEnabled(False)
        w = EvalWorker(
            self.paths.urdf, self.paths.config, self.paths.shape_pkl,
            self.paths.smpl_dir, pkl, eval_yaml, device=self.device,
        )
        w.log.connect(lambda line: self._status.setText(line))
        w.failed.connect(self._on_reeval_failed)
        w.finished_ok.connect(lambda s: self.load_yaml(s))
        w.finished.connect(self._on_reeval_done)
        self._worker = w
        w.start()

    def _on_reeval_failed(self, msg: str) -> None:
        self._status.setText('eval failed — see details')
        QMessageBox.warning(self, 'Evaluate failed', msg)

    def _on_reeval_done(self) -> None:
        self._worker = None
        self._reeval_btn.setEnabled(True)
        self._prune_btn.setEnabled(self._motion_pkl is not None)
        self._thr_commit.setEnabled(self._motion_pkl is not None)
