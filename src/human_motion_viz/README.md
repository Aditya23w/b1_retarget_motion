# human_motion_viz

Standalone human-body visualizer for AMASS / SMPL motion clips. Independent
of `tahiti_b1_retarget` -- use it to sanity-check what the source dataset
motion looks like on a human body before / outside of robot retargeting.

Two backends:

- `skeleton` -- matplotlib 3D stick-figure of the 22 SMPL body joints.
  Zero GL deps, runs anywhere, can dump to mp4.
- `mesh` -- Open3D interactive viewer of the full SMPL surface mesh.
  Hotkeys: `space` pause, `r` reset, `s` screenshot, `q` quit.

## Quick start

```bash
conda activate omnih2o
export PYTHONPATH=$PWD/src/human_motion_viz:$PYTHONPATH
export SMPL=/home/aditya/Projects/human2humanoid/data/smpl
export AMASS=/home/aditya/Projects/human2humanoid/data/AMASS/AMASS_Complete

# matplotlib skeleton, live
python -m human_motion_viz.cli \
  --amass "$AMASS"/SFU/0008/0008_Walking001_stageii.npz \
  --backend skeleton

# matplotlib skeleton, save mp4
python -m human_motion_viz.cli \
  --amass "$AMASS"/SFU/0008/0008_Walking001_stageii.npz \
  --backend skeleton --save out/human_viz/walk.mp4

# open3d mesh viewer
python -m human_motion_viz.cli \
  --amass "$AMASS"/SFU/0008/0008_Walking001_stageii.npz \
  --backend mesh
```

`--smpl-model-dir` is optional if `$SMPL` is set. `--gender` defaults
to neutral. `--betas-from out/shape_tahiti.pkl` swaps the AMASS clip
betas for the shape-fit betas (handy for an apples-to-apples body shape
against the retargeted robot).
