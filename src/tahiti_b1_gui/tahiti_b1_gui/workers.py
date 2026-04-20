"""Subprocess-based pipeline workers.

Each worker runs pipeline stages as separate ``QProcess`` invocations of
the existing ``tahiti_b1_retarget`` CLIs. Keeping CUDA / PyTorch inside
their own short-lived processes avoids the double-free that happens when
a torch CUDA context is created inside a QThread and then torn down
alongside the Qt event loop at process exit.

Public signals on every worker:
  - ``log(str)``        : one line of captured stdout/stderr
  - ``stage(str)``      : current pipeline stage name
  - ``finished_ok(obj)``: payload varies per worker, emitted on success
  - ``failed(str)``     : diagnostic message if a stage returns non-zero
  - ``finished()``      : emitted exactly once, success or failure
"""
from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import yaml
from PyQt5.QtCore import QObject, QProcess, pyqtSignal


# ------------------------------------------------------------------- base
class _PipelineWorker(QObject):
    log = pyqtSignal(str)
    stage = pyqtSignal(str)
    # (current, total) — total=0 means indeterminate for this stage
    progress = pyqtSignal(int, int)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()

    # tqdm prints e.g. "clips:  10%|#         | 20/200 [00:32<04:48, ...]"
    _TQDM_RE = re.compile(r'(\d+)\s*/\s*(\d+)\s*\[')

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._proc: Optional[QProcess] = None
        self._done = False
        self._cancelled = False

    # -------------------------------------------------------- process plumbing
    def _run_cmd(self, stage: str, argv: List[str],
                 on_success, on_failure=None) -> None:
        """Run ``argv`` as a child process, streaming stdout/stderr as log.

        ``on_success`` is called with no args when the process exits with
        code 0. ``on_failure`` (or the default failure path) is called when
        it exits non-zero or errors. The caller is responsible for chaining
        further stages inside ``on_success``.
        """
        self.stage.emit(stage)

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        buf = {'tail': ''}

        def drain():
            chunk = bytes(proc.readAllStandardOutput()).decode(errors='replace')
            if not chunk:
                return
            buf['tail'] += chunk
            # Treat both \n and \r as line boundaries so tqdm redraws show up.
            while True:
                i_n = buf['tail'].find('\n')
                i_r = buf['tail'].find('\r')
                cands = [i for i in (i_n, i_r) if i >= 0]
                if not cands:
                    break
                i = min(cands)
                line, buf['tail'] = buf['tail'][:i], buf['tail'][i + 1:]
                if line.strip():
                    self.log.emit(line)
                    m = self._TQDM_RE.search(line)
                    if m:
                        self.progress.emit(int(m.group(1)), int(m.group(2)))

        def on_finished(code: int, status: int):
            drain()
            if buf['tail'].strip():
                self.log.emit(buf['tail'])
                buf['tail'] = ''
            self._proc = None
            if self._cancelled:
                self._emit_failed(f'[{stage}] cancelled')
                return
            if status != QProcess.NormalExit or code != 0:
                (on_failure or self._emit_failed)(
                    f'[{stage}] exited with code {code} (status={status})'
                )
                return
            on_success()

        def on_error(err):
            drain()
            self._proc = None
            self._emit_failed(f'[{stage}] QProcess error: {err}')

        proc.readyReadStandardOutput.connect(drain)
        proc.finished.connect(on_finished)
        proc.errorOccurred.connect(on_error)

        self._proc = proc
        self.log.emit(f'$ {" ".join(argv)}')
        proc.start(argv[0], argv[1:])

    def _emit_failed(self, msg: str) -> None:
        if self._done:
            return
        self._done = True
        self.failed.emit(msg)
        self.finished.emit()

    def _emit_ok(self, payload) -> None:
        if self._done:
            return
        self._done = True
        self.finished_ok.emit(payload)
        self.finished.emit()

    # ------------------------------------------------------------ public API
    def cancel(self) -> None:
        self._cancelled = True
        if self._proc is not None:
            self._proc.kill()


# ----------------------------------------------------------------- shape fit
class ShapeFitWorker(_PipelineWorker):
    def __init__(self, urdf: Path, config: Path, smpl_dir: Path,
                 out_pkl: Path, gender: str = 'neutral',
                 device: str = 'cpu', parent: Optional[QObject] = None):
        super().__init__(parent)
        self.urdf = urdf
        self.config = config
        self.smpl_dir = smpl_dir
        self.out_pkl = out_pkl
        self.gender = gender
        self.device = device

    def start(self) -> None:
        argv = [
            sys.executable, '-u', '-m', 'tahiti_b1_retarget.fit_shape',
            '--urdf', str(self.urdf),
            '--config', str(self.config),
            '--smpl-model-dir', str(self.smpl_dir),
            '--gender', self.gender,
            '--out', str(self.out_pkl),
            '--device', self.device,
        ]
        self._run_cmd('shape_fit', argv,
                      on_success=lambda: self._emit_ok(str(self.out_pkl)))


# --------------------------------------------------------------- retarget
class RetargetWorker(_PipelineWorker):
    """fit_motion (single clip) -> postprocess -> evaluate, as subprocesses.

    Emits ``finished_ok`` with ``(motion_pkl, eval_yaml)`` on success.
    """
    def __init__(self, urdf: Path, config: Path, shape_pkl: Path,
                 smpl_dir: Path, clip_npz: Path, out_pkl: Path,
                 eval_yaml: Path, device: str = 'cuda',
                 parent: Optional[QObject] = None):
        super().__init__(parent)
        self.urdf = urdf
        self.config = config
        self.shape_pkl = shape_pkl
        self.smpl_dir = smpl_dir
        self.clip_npz = clip_npz
        self.out_pkl = out_pkl
        self.eval_yaml = eval_yaml
        self.device = device
        # fit_motion writes here first; postprocess then consumes it.
        self._raw_pkl = out_pkl.with_name(out_pkl.stem + '.raw.pkl')

    def start(self) -> None:
        self._step_fit_motion()

    # ------------------------------------------------------------- stages
    def _step_fit_motion(self) -> None:
        argv = [
            sys.executable, '-u', '-m', 'tahiti_b1_retarget.fit_motion',
            '--urdf', str(self.urdf),
            '--config', str(self.config),
            '--shape-fit', str(self.shape_pkl),
            '--smpl-model-dir', str(self.smpl_dir),
            '--out', str(self._raw_pkl),
            '--device', self.device,
            '--batch-clips', '1',
            str(self.clip_npz),
        ]
        self._run_cmd('fit_motion', argv, on_success=self._step_postprocess)

    def _step_postprocess(self) -> None:
        argv = [
            sys.executable, '-u', '-m', 'tahiti_b1_retarget.postprocess',
            '--in', str(self._raw_pkl),
            '--out', str(self.out_pkl),
            '--config', str(self.config),
            '--urdf', str(self.urdf),
        ]
        self._run_cmd('postprocess', argv, on_success=self._step_evaluate)

    def _step_evaluate(self) -> None:
        argv = [
            sys.executable, '-u', '-m', 'tahiti_b1_retarget.evaluate',
            '--motion', str(self.out_pkl),
            '--shape-fit', str(self.shape_pkl),
            '--urdf', str(self.urdf),
            '--config', str(self.config),
            '--smpl-model-dir', str(self.smpl_dir),
            '--device', self.device,
            '--report', str(self.eval_yaml),
        ]
        self._run_cmd(
            'evaluate', argv,
            on_success=lambda: self._emit_ok(
                (str(self.out_pkl), str(self.eval_yaml))
            ),
        )


# ------------------------------------------------------------------ evaluate
class DatasetRetargetWorker(_PipelineWorker):
    """Retarget every .npz under a folder into one dataset-level pkl.

    Layout produced::

        out_dir/<dataset>/<dataset>.pkl          # merged dict of all clips
        out_dir/<dataset>/<dataset>.eval.yaml    # full eval report
        out_dir/<dataset>/<dataset>.new.raw.pkl  # per-run fit_motion output
        out_dir/<dataset>/<dataset>.new.pkl      # per-run postprocessed output

    Resume: if the dataset pkl already exists, clips whose ``.npz`` stem is
    a key in it are skipped. If *every* clip is already present, the worker
    skips straight to the evaluate step so the ``.eval.yaml`` stays fresh.

    Stages emitted: ``enumerate`` -> ``fit_motion`` -> ``postprocess`` ->
    ``merge`` -> ``evaluate``. Per-stage progress signals carry clip counts
    parsed from tqdm output (``fit_motion`` / ``postprocess``) or set
    explicitly by the worker (``merge``).
    """
    def __init__(self, urdf: Path, config: Path, shape_pkl: Path,
                 smpl_dir: Path, folder: Path, dataset_dir: Path,
                 dataset_name: str, device: str = 'cuda',
                 batch_clips: int = 8, resume: bool = True,
                 parent: Optional[QObject] = None):
        super().__init__(parent)
        self.urdf = urdf
        self.config = config
        self.shape_pkl = shape_pkl
        self.smpl_dir = smpl_dir
        self.folder = folder
        self.dataset_dir = dataset_dir
        self.name = dataset_name
        self.device = device
        self.batch_clips = batch_clips
        self.resume = resume

        self._final_pkl = self.dataset_dir / f'{self.name}.pkl'
        self._new_raw_pkl = self.dataset_dir / f'{self.name}.new.raw.pkl'
        self._new_pkl = self.dataset_dir / f'{self.name}.new.pkl'
        self._new_report = self._new_pkl.with_suffix('.report.yaml')
        self._eval_yaml = self.dataset_dir / f'{self.name}.eval.yaml'
        # Persistent manifest of clip stems dropped by the feasibility
        # filter; stems listed here are not re-processed on resume.
        self._dropped_yaml = self.dataset_dir / f'{self.name}.dropped.yaml'
        self._pending: List[Path] = []
        self._total_requested = 0

    # ------------------------------------------------------------- entry
    def start(self) -> None:
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

        self.stage.emit('enumerate')
        all_npz = sorted(self.folder.rglob('*.npz'))
        if not all_npz:
            self._emit_failed(f'no .npz files under {self.folder}')
            return
        self.log.emit(f'found {len(all_npz)} .npz under {self.folder}')

        existing_keys: set = set()
        dropped_keys: set = set()
        if self.resume and self._final_pkl.is_file():
            try:
                with open(self._final_pkl, 'rb') as f:
                    existing_keys = set(pickle.load(f).keys())
                self.log.emit(
                    f'resume: {len(existing_keys)} clips already in '
                    f'{self._final_pkl.name}'
                )
            except Exception as exc:                # corrupt pkl -> full rerun
                self.log.emit(f'warn: failed to read existing pkl ({exc}); '
                              f'treating as empty')
                existing_keys = set()
        if self.resume and self._dropped_yaml.is_file():
            try:
                with open(self._dropped_yaml, 'r') as f:
                    payload = yaml.safe_load(f) or {}
                dropped_keys = set((payload.get('dropped') or {}).keys())
                if dropped_keys:
                    self.log.emit(
                        f'resume: skipping {len(dropped_keys)} clips '
                        f'previously dropped by feasibility filter'
                    )
            except Exception as exc:
                self.log.emit(f'warn: dropped manifest unreadable ({exc})')

        skip_keys = existing_keys | dropped_keys
        self._pending = [p for p in all_npz if p.stem not in skip_keys]
        self._total_requested = len(all_npz)
        n_skipped = len(all_npz) - len(self._pending)
        self.log.emit(
            f'to process: {len(self._pending)} new clips '
            f'(skipping {n_skipped} already done)'
        )
        self.progress.emit(n_skipped, len(all_npz))

        if not self._pending:
            # nothing new -> just refresh the eval yaml so the GUI has
            # something consistent to show.
            self._step_evaluate()
            return

        self._step_fit_motion()

    # --------------------------------------------------------- fit_motion
    def _step_fit_motion(self) -> None:
        argv = [
            sys.executable, '-u', '-m', 'tahiti_b1_retarget.fit_motion',
            '--urdf', str(self.urdf),
            '--config', str(self.config),
            '--shape-fit', str(self.shape_pkl),
            '--smpl-model-dir', str(self.smpl_dir),
            '--out', str(self._new_raw_pkl),
            '--device', self.device,
            '--batch-clips', str(self.batch_clips),
        ]
        argv.extend(str(p) for p in self._pending)
        self._run_cmd('fit_motion', argv, on_success=self._step_postprocess)

    # --------------------------------------------------------- postprocess
    def _step_postprocess(self) -> None:
        argv = [
            sys.executable, '-u', '-m', 'tahiti_b1_retarget.postprocess',
            '--in', str(self._new_raw_pkl),
            '--out', str(self._new_pkl),
            '--config', str(self.config),
            '--urdf', str(self.urdf),
        ]
        self._run_cmd('postprocess', argv, on_success=self._step_merge)

    # -------------------------------------------------------------- merge
    def _step_merge(self) -> None:
        """Merge the newly-processed clips into the dataset pkl in-process.

        Pickle I/O is fast enough that doing it on the GUI thread (via the
        signal handler) is acceptable for dataset sizes up to low-millions
        of frames. Runs under QProcess' finished handler, which is on the
        main thread.
        """
        self.stage.emit('merge')
        try:
            with open(self._new_pkl, 'rb') as f:
                new_data = pickle.load(f)
        except Exception as exc:
            self._emit_failed(f'[merge] cannot read {self._new_pkl}: {exc}')
            return

        merged: dict
        if self._final_pkl.is_file():
            try:
                with open(self._final_pkl, 'rb') as f:
                    merged = pickle.load(f)
            except Exception as exc:
                self.log.emit(
                    f'[merge] existing pkl unreadable ({exc}); starting fresh'
                )
                merged = {}
        else:
            merged = {}

        added = 0
        for k, v in new_data.items():
            if k not in merged:
                added += 1
            merged[k] = v
        self.log.emit(
            f'[merge] wrote {len(merged)} clips '
            f'({added} new this run) -> {self._final_pkl.name}'
        )

        try:
            with open(self._final_pkl, 'wb') as f:
                pickle.dump(merged, f)
        except Exception as exc:
            self._emit_failed(f'[merge] write failed: {exc}')
            return

        # Update the persistent skip manifest with (a) clips the postprocess
        # feasibility filter dropped this run, and (b) clips fit_motion
        # couldn't even load (e.g. AMASS ``neutral_stagei.npz`` metadata
        # files that have no pose_body). Without (b), resume would retry
        # those unreadable clips on every run forever.
        new_skipped: dict = {}
        if self._new_report.is_file():
            try:
                with open(self._new_report, 'r') as f:
                    report = yaml.safe_load(f) or {}
                for k, v in (report.get('dropped') or {}).items():
                    new_skipped[k] = f'feasibility: {v}'
            except Exception as exc:
                self.log.emit(f'[merge] warn: reading new report: {exc}')
        # Any pending clip that produced no key in new_data was skipped by
        # fit_motion (unreadable / load error).
        attempted = {p.stem for p in self._pending}
        produced = set(new_data.keys())
        unreadable = attempted - produced - set(new_skipped.keys())
        for stem in unreadable:
            new_skipped[stem] = 'unreadable (fit_motion skipped)'

        if new_skipped:
            existing: dict = {}
            if self._dropped_yaml.is_file():
                try:
                    with open(self._dropped_yaml, 'r') as f:
                        existing = (yaml.safe_load(f) or {}).get('dropped') or {}
                except Exception:
                    existing = {}
            existing.update(new_skipped)
            try:
                with open(self._dropped_yaml, 'w') as f:
                    yaml.safe_dump({'dropped': existing}, f, sort_keys=False)
                self.log.emit(
                    f'[merge] skip manifest now lists '
                    f'{len(existing)} clips ({len(new_skipped)} new)'
                )
            except Exception as exc:
                self.log.emit(f'[merge] warn: writing skip manifest: {exc}')

        # clean up per-run intermediates now that the merge is persisted
        for p in (self._new_raw_pkl, self._new_pkl, self._new_report):
            try:
                p.unlink()
            except FileNotFoundError:
                pass

        self._step_evaluate()

    # ----------------------------------------------------------- evaluate
    def _step_evaluate(self) -> None:
        if not self._final_pkl.is_file():
            self._emit_failed(f'no dataset pkl to evaluate ({self._final_pkl})')
            return
        argv = [
            sys.executable, '-u', '-m', 'tahiti_b1_retarget.evaluate',
            '--motion', str(self._final_pkl),
            '--shape-fit', str(self.shape_pkl),
            '--urdf', str(self.urdf),
            '--config', str(self.config),
            '--smpl-model-dir', str(self.smpl_dir),
            '--device', self.device,
            '--report', str(self._eval_yaml),
        ]
        self._run_cmd(
            'evaluate', argv,
            on_success=lambda: self._emit_ok(
                (str(self._final_pkl), str(self._eval_yaml))
            ),
        )


class EvalWorker(_PipelineWorker):
    """Run just the evaluate CLI on an existing motion pkl."""
    def __init__(self, urdf: Path, config: Path, shape_pkl: Path,
                 smpl_dir: Path, motion_pkl: Path, eval_yaml: Path,
                 device: str = 'cuda', parent: Optional[QObject] = None):
        super().__init__(parent)
        self.urdf = urdf
        self.config = config
        self.shape_pkl = shape_pkl
        self.smpl_dir = smpl_dir
        self.motion_pkl = motion_pkl
        self.eval_yaml = eval_yaml
        self.device = device

    def start(self) -> None:
        argv = [
            sys.executable, '-u', '-m', 'tahiti_b1_retarget.evaluate',
            '--motion', str(self.motion_pkl),
            '--shape-fit', str(self.shape_pkl),
            '--urdf', str(self.urdf),
            '--config', str(self.config),
            '--smpl-model-dir', str(self.smpl_dir),
            '--device', self.device,
            '--report', str(self.eval_yaml),
        ]
        self._run_cmd('evaluate', argv,
                      on_success=lambda: self._emit_ok(str(self.eval_yaml)))
