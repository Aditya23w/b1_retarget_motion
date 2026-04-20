"""Tahiti B1 retargeting GUI — main window.

Wires the three tabs (Motion / Visualization / Evaluation) and the
cross-tab signals:

  - MotionTab.retarget_done  -> VizTab.select_pkl  (refresh + highlight)
                             -> EvalTab.load_yaml  (show metrics)
                             -> switch to Eval tab
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication, QMainWindow, QTabWidget

from .paths import WsPaths
from .tabs.eval_tab import EvalTab
from .tabs.motion_tab import MotionTab
from .tabs.viz_tab import VizTab


class TahitiGui(QMainWindow):
    def __init__(self, paths: WsPaths, device: str = 'cuda'):
        super().__init__()
        self.setWindowTitle('Tahiti B1 — AMASS Retargeting GUI')
        self.resize(1200, 780)

        self._tabs = QTabWidget(self)
        self.setCentralWidget(self._tabs)

        self._motion = MotionTab(paths, device=device)
        self._viz = VizTab(paths)
        self._eval = EvalTab(paths, device=device)

        self._tabs.addTab(self._motion, 'Motion Selection')
        self._tabs.addTab(self._viz, 'Visualization')
        self._tabs.addTab(self._eval, 'Evaluation')

        # cross-tab wiring
        self._motion.retarget_done.connect(self._on_retarget_done)
        self._motion.dataset_done.connect(self._on_retarget_done)

        self.statusBar().showMessage(
            f'workspace: {paths.root} | device: {device}'
        )

    def _on_retarget_done(self, motion_pkl: str, eval_yaml: str) -> None:
        self._viz.select_pkl(motion_pkl)
        self._eval.load_yaml(eval_yaml)
        # jump user straight to the Eval tab where the fresh metrics live
        self._tabs.setCurrentWidget(self._eval)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, default=None,
                    help='workspace root (defaults to cwd-walk-up)')
    ap.add_argument('--device', default='cuda',
                    help='device for fit_motion / evaluate (cuda|cpu)')
    args = ap.parse_args()

    paths = WsPaths.discover(args.workspace)

    app = QApplication(sys.argv)
    win = TahitiGui(paths, device=args.device)
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
