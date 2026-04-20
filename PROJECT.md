# Tahiti B1 — AMASS Motion Retargeting

A ROS 2 workspace containing three packages:

- `tahiti_b1_description` — URDF, meshes, and launch files for the
  Tahiti B1 31-DoF humanoid.
- `tahiti_b1_retarget` — a gradient-IK pipeline that retargets AMASS
  human motion-capture clips to the Tahiti B1 skeleton.
- `human_motion_viz` — standalone human-body visualizer for AMASS / SMPL
  clips. Independent of the retargeting pipeline; used to sanity-check
  what a source dataset clip looks like on a human body.

The retargeter is modelled after the PHC / OmniH2O / ASAP recipe:
differentiable forward kinematics in PyTorch, SMPL shape fit for limb
proportions, per-clip Adam IK over (root pose, joint angles) against
SMPL keypoint targets.

---

## 1. Goal & scope

Take raw AMASS2 (`.npz`, SMPL-X–parameterized, stageii) and produce a
motion pickle that can drive the Tahiti B1 in simulation or train an RL
tracking controller (ExBody / OmniH2O / ASAP style).

Output schema:
```python
{
  clip_name: {
    'dof_pos':     (T, 31) float32,   # joint angles, URDF actuated order
    'root_trans':  (T, 3)  float32,   # pelvis xyz in world
    'root_rot':    (T, 4)  float32,   # wxyz
    'keypoint_pos':(T, K, 3) float32, # post-IK keypoint positions
    'fps':         30.0,
    'final_kp_err': float,             # RMSE after IK
    'source':      '.../stageii.npz',
  },
  ...
}
```

---

## 2. Robot — Tahiti B1

Floating-base humanoid with **34 links, 31 revolute DoF**:

| Chain | DoF | Joints |
|-------|-----|--------|
| Left leg  | 6 | hip_pitch, hip_roll, hip_yaw, knee, ankle_roll, ankle_pitch |
| Right leg | 6 | same order |
| Waist     | 3 | yaw → pitch → roll (pelvis → torso) |
| Left arm  | 7 | shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw |
| Right arm | 7 | same order |
| Neck      | 2 | yaw, pitch |

**Notable URDF quirks** the FK module handles explicitly:

- Hip-pitch and shoulder-pitch axes are tilted `[0, 0.966, 0.259]`
  (~15° splay), G1-style.
- Waist yaw has an asymmetric limit `[-π, +π/2]`.
- The `<mujoco>` block and `world`/`floating_base_joint` are commented
  out in the URDF; the MJCF builder re-enables them automatically.

Tahiti body-frame convention (from URDF joint origins):
`+X = forward`, `+Y = left`, `+Z = up`.

---

## 3. AMASS / SMPL interface

Each AMASS `.npz` supplies pre-split tensors we consume directly:

| Key | Shape | Meaning |
|-----|-------|---------|
| `root_orient` | `(N, 3)`  | Axis-angle body root rotation, already bakes Y-up→Z-up |
| `pose_body`   | `(N, 63)` | 21 body joints × 3 (axis-angle) |
| `trans`       | `(N, 3)`  | Pelvis translation (world, Z-up in stageii) |
| `betas`       | `(16,)`   | SMPL shape parameters (we keep first 10) |
| `gender`      | scalar    | `neutral` / `male` / `female` |
| `mocap_frame_rate` | scalar | Typically 60/100/120 Hz, resampled to 30 Hz |

The pipeline is SMPL-variant agnostic for body joints — `SMPL_JOINT_NAMES`
covers only the 22-joint (+ L/R Hand = 24) body hierarchy shared by
SMPL, SMPL-H and SMPL-X. For vanilla SMPL the last 6 dims of
`body_pose` are zero-padded. For SMPL-H/X we pass zero hand poses.

---

## 4. Pipeline

```
                       ┌────────────────────┐
                       │  AMASS stageii .npz │
                       └─────────┬──────────┘
                                 │
              ┌──────────────────▼──────────────────┐
              │   smpl_utils.load_amass_npz         │
              │   (pose_body, root_orient, trans)   │
              └──────────────────┬──────────────────┘
                                 │
             ┌───────────────────▼────────────────────┐
             │  smplx.SMPL(betas=fit, gender=…).fwd   │
             │  → joint positions in AMASS world (Z-up) │
             └───────────────────┬────────────────────┘
                                 │           (shape from fit_shape.py)
                                 │
    ┌──┐                         │          ┌───────────────────────┐
    │T │  TahitiFK(URDF)         │          │ body_frame_offset_quat │
    │  │  (batched PyTorch FK)   │          │  (Tahiti↔SMPL axes)   │
    └──┘          │              │          └──────────┬────────────┘
                  │              │                     │
                  │     ┌────────▼─────────────────────▼─────┐
                  └────▶│ fit_motion.py Adam IK (per clip)   │
                        │  vars: (root_trans, root_quat, q)  │
                        │  loss: kp MSE + smooth(v+a) +       │
                        │        limit barrier + root anchor  │
                        └────────────────┬────────────────────┘
                                         │
                        ┌────────────────▼──────────────────┐
                        │  postprocess.py                    │
                        │  ground_adjust + foot_skate fix +  │
                        │  feasibility filter                │
                        └────────────────┬──────────────────┘
                                         │
                               ┌─────────▼─────────┐
                               │ amass_tahiti.pkl  │
                               └───────────────────┘
```

### 4.1 Shape fit (`fit_shape.py`, ~30 s CPU)

Robot in URDF zero pose → keypoint positions via `TahitiFK`.
SMPL in canonical zero pose + Y-up→Z-up rotation baked in via
`global_orient = (π/2, 0, 0)` → keypoint positions.
Adam over 10 SMPL `betas` + 1 scalar scale, minimising keypoint MSE
plus a weak beta regularizer (`0.002 · ‖β‖²`) that keeps shapes
inside the realistic SMPL manifold.

Typical converged state: `scale ≈ 0.89`, `β ∈ ±1.6`.

### 4.2 Motion fit (`fit_motion.py`, ~40 s/clip CPU)

Per clip:

1. SMPL FK with fitted betas → `(T, 22, 3)` body joint positions in
   AMASS world frame.
2. Resample to 30 Hz.
3. Build keypoint targets via `joint_matches` + `extend_config`.
4. Initialise `(root_pos, root_quat, q)`:
   - `root_pos` = SMPL pelvis.
   - `root_quat` = `smpl_root_q * body_frame_offset_quat`.
   - `q` = joint-limit midpoint.
5. Adam for 800 iterations minimising
   ```
   w_kp  · Σ ‖kp_robot − kp_smpl‖²      (per-keypoint weights)
 + w_vel · Σ ‖q[t] − q[t-1]‖²
 + w_acc · Σ ‖q[t] − 2q[t-1] + q[t-2]‖²
 + w_lim · Σ soft_hinge(q vs [lo, hi])
 + w_root · Σ (1 − |root_q · root_q_init|)
   ```
6. Clamp `q` to joint limits, recompute final keypoints for tracking
   rewards, serialise.

Config knobs in `configs/tahiti_keypoints.yaml` under `optimizer.motion_fit`.

### 4.3 Postprocess (`postprocess.py`)

- **Ground adjust**: shift every frame so the lowest foot in the clip
  sits on `z = 0`.
- **Foot-skate reduction**: for stance frames (foot low + slow),
  subtract the XY drift of the foot so it stays planted.
- **Feasibility filter**: drop clips with final RMSE > 8 cm,
  `|root_accel| > 80 m/s²`, or joint-limit saturation on >20 % of
  frames. Writes a YAML report alongside the pickle.

### 4.4 Visualisation (`viz_mujoco.py`)

Loads the MJCF, plays back `dof_pos` / `root_trans` / `root_rot` at
the clip fps in MuJoCo's passive viewer.

---

## 5. Module map

```
src/tahiti_b1_retarget/
├── package.xml                    # ament_python manifest
├── setup.py, setup.cfg            # console-script entry points
├── README.md                      # user-facing README
├── configs/
│   └── tahiti_keypoints.yaml      # joint pairs, weights, optimizer hp
├── assets/
│   ├── README.md                  # MJCF build notes
│   ├── tahiti_b1.xml              # compiled MJCF (built on demand)
│   └── meshes/                    # local copy next to the MJCF
├── scripts/
│   └── run_pipeline.sh            # shape → motion → postprocess driver
└── tahiti_b1_retarget/
    ├── __init__.py
    ├── urdf_kin.py                # URDF parser → flat kinematic chain
    ├── rotations.py               # wxyz quaternion / rpy utilities
    ├── fk_batch.py                # batched differentiable FK (PyTorch)
    ├── smpl_utils.py              # AMASS loader, SMPL build, joint names
    ├── fit_shape.py               # shape fit (Adam on betas + scale)
    ├── fit_motion.py              # per-clip gradient IK
    ├── postprocess.py             # ground / foot / feasibility
    ├── urdf_to_mjcf.py            # URDF → standalone MJCF compiler
    └── viz_mujoco.py              # MuJoCo playback of a clip
```

| File | Responsibility | Key symbols |
|------|---------------|------------|
| `urdf_kin.py` | Parse URDF → topologically sorted `(parent_idx, origin_xyz, origin_rpy, axis, joint_type, dof_index, joint_limits)`. No urdfpy/pinocchio dependency. | `UrdfChain` |
| `rotations.py` | Quaternion multiply, rotate-vec, axis-angle → quat, rpy → quat, normalize. All autograd-friendly. | `quat_mul`, `quat_rotate_vec`, `rpy_to_quat` |
| `fk_batch.py` | `nn.Module` that takes `(B, 3)`/`(B, 4)`/`(B, 31)` → `(B, L, 3)`/`(B, L, 4)` per-link pose. Uses list-append + `torch.stack` so autograd sees no inplace writes. Exposes `keypoint_positions(link_pos, link_quat, names, offsets)`. | `TahitiFK` |
| `smpl_utils.py` | AMASS loader tolerant of stageii/older formats. `build_smpl_model` auto-resolves `model_path` whether the user passes the pickle folder or its parent. `smpl_joints_from_params` pads SMPL `body_pose` from AMASS's 63 dims to 69 when the loaded model is vanilla SMPL. | `load_amass_npz`, `build_smpl_model`, `smpl_joints_from_params`, `SMPL_JOINT_NAMES` |
| `fit_shape.py` | One-off fit: SMPL T-pose → Tahiti T-pose. Beta reg `0.002·‖β‖²`. Writes `{betas, scale, gender, model_type, num_betas, target_keypoints}`. | `fit_shape`, CLI `main` |
| `fit_motion.py` | Per-clip IK. Handles resampling, global rotation (rpy or axis-angle), body-frame offset init, Adam loop, quat renormalisation, limit clamp, pickle serialisation. | `fit_motion`, `_solve_clip_ik`, `_global_rot_quat` |
| `postprocess.py` | Stateless numpy operations on the motion pickle. | `ground_adjust`, `reduce_foot_skate`, `feasibility_check`, `postprocess` |
| `urdf_to_mjcf.py` | Un-comments `<mujoco>`/world/float-joint blocks, strips `package://` prefixes, compiles through `mujoco.MjModel.from_xml_path`, writes the compiled MJCF via `mj_saveLastXML`, copies meshes into a sibling `meshes/` folder, rewrites `meshdir="meshes"`. | `build_mjcf`, CLI `main` |
| `viz_mujoco.py` | Streams one retargeted clip to `mujoco.viewer.launch_passive`. Assumes URDF-derived MJCF preserves joint order. | `play`, CLI `main` |

---

## 6. Configuration — `tahiti_keypoints.yaml`

```yaml
robot: tahiti_b1
smpl_model: smpl          # 'smpl' | 'smplh' | 'smplx'
num_betas: 10

# Global rotation applied to SMPL joints after FK (AMASS world → retarget world).
# AMASS2 stageii is already Z-up, so identity is correct.
global_rot_rpy: [0.0, 0.0, 0.0]

# Body-frame quaternion carrying the Tahiti↔SMPL axes swap into root_quat init.
# Tahiti:  +X fwd, +Y left, +Z up
# SMPL:    +X left, +Y up,  +Z fwd
body_frame_offset_quat: [0.5, -0.5, -0.5, -0.5]

# 16 primary keypoint pairs: [smpl_joint, tahiti_link, weight]
joint_matches:
  - [Pelvis,     pelvis,                    1.0]
  - [L_Hip,      left_hip_pitch_link,       1.0]
  - ...
  - [R_Wrist,    right_wrist_yaw_link,      1.0]

# Virtual keypoints extended off an existing link.
extend_config:
  - {name: head,       parent_link: neck_pitch_link,          local_offset: [0,0,0.12], smpl_match: Head,    weight: 0.5}
  - {name: left_toe,   parent_link: left_ankle_pitch_link,    local_offset: [0.12,0,-0.04], smpl_match: L_Foot, weight: 0.5}
  - {name: right_toe,  parent_link: right_ankle_pitch_link,   local_offset: [0.12,0,-0.04], smpl_match: R_Foot, weight: 0.5}
  - {name: left_hand,  parent_link: left_wrist_yaw_link,      local_offset: [0.08,0,0],  smpl_match: L_Hand, weight: 0.3}
  - {name: right_hand, parent_link: right_wrist_yaw_link,     local_offset: [0.08,0,0],  smpl_match: R_Hand, weight: 0.3}

optimizer:
  shape_fit:  { iters: 2000, lr: 0.05 }
  motion_fit:
    iters: 800
    lr: 0.03
    w_keypoint:    1.0
    w_smooth_vel:  0.05
    w_smooth_accel: 0.01
    w_joint_limit: 10.0
    w_root_orient: 5.0     # strong pull toward smpl_root_q * body_offset
  resample_fps: 30
```

---

## 7. Usage

### 7.0 Data layout — `src/data/`

All inputs and outputs now live under `src/data/` so the workspace is
self-contained:

```
src/data/
├── smpl/                 # vanilla SMPL body models
│   ├── SMPL_NEUTRAL.pkl  # ← default; matches smpl_model: smpl in the yaml
│   ├── SMPL_MALE.pkl
│   └── SMPL_FEMALE.pkl
├── AMASS/
│   └── AMASS_Complete/   # AMASS stageii .npz clips (by sub-dataset)
│       └── SFU/0008/0008_Walking001_stageii.npz   # validation clip
├── ACCAD/                # raw .c3d mocap (NOT directly consumable — needs
│                         # AMASS .npz conversion before use with the pipeline)
└── tahiti_b1/            # pipeline outputs (shape pickle, motion pickles)
```

Current state (smoke-tested 2026-04-18):

- `src/data/smpl/*.pkl` — load cleanly under the `omnih2o` conda env.
- `src/data/AMASS/AMASS_Complete/SFU/0008/0008_Walking001_stageii.npz` —
  loads as `pose_body (3225,63)`, 120 Hz, as expected.
- `src/data/AMASS/AMASS_Complete/` currently contains only the `SFU`
  subset. Other AMASS sub-datasets must be downloaded/extracted here
  before a full pass.
- `src/data/tahiti_b1/shape_optimized_v1.pkl` — legacy tuple format
  with betas outside the realistic SMPL manifold. **Incompatible**
  with the current `fit_motion.py --shape-fit` (which expects a dict).
  Regenerate via step 1 below.
- `src/data/tahiti_b1/amass_all.pkl` — empty placeholder; overwritten
  by step 2.

### 7.1 Commands

Conda environment `omnih2o` already has all deps (torch, smplx,
mujoco, chumpy, numpy, yaml, tqdm).

```bash
conda activate omnih2o
cd /home/aditya/b1_ros2_ws
export PYTHONPATH=$PWD/src/tahiti_b1_retarget:$PYTHONPATH
export URDF=$PWD/src/tahiti_b1_description/urdf/tahiti_b1.urdf
export CFG=$PWD/src/tahiti_b1_retarget/configs/tahiti_keypoints.yaml
export SMPL=$PWD/src/data/smpl
export AMASS=$PWD/src/data/AMASS/AMASS_Complete
export MJCF=$PWD/src/tahiti_b1_retarget/assets/tahiti_b1.xml
export OUT=$PWD/src/data/tahiti_b1
mkdir -p "$OUT"

# one-time MJCF build (already done for this checkout)
python -m tahiti_b1_retarget.urdf_to_mjcf --urdf "$URDF" \
  --meshes "$PWD/src/tahiti_b1_description/meshes" --out "$MJCF"

# 1. shape fit  → writes $OUT/shape_tahiti.pkl (dict schema)
python -m tahiti_b1_retarget.fit_shape --urdf "$URDF" --config "$CFG" \
  --smpl-model-dir "$SMPL" --gender neutral --out "$OUT"/shape_tahiti.pkl

# 2. motion fit (single clip or glob under $AMASS)
# --batch-clips N solves N clips jointly (pads to T_max). On the RTX 5080
# Laptop, --batch-clips 8 cuts wall time per clip ~6.5x vs --batch-clips 1.
python -m tahiti_b1_retarget.fit_motion --urdf "$URDF" --config "$CFG" \
  --shape-fit "$OUT"/shape_tahiti.pkl --smpl-model-dir "$SMPL" \
  --out "$OUT"/amass_raw.pkl --device cuda --batch-clips 8 \
  "$AMASS"/SFU/0008/0008_Walking001_stageii.npz

# 3. postprocess
python -m tahiti_b1_retarget.postprocess --in "$OUT"/amass_raw.pkl \
  --out "$OUT"/amass_tahiti.pkl --config "$CFG" --urdf "$URDF"

# 4. visualize (needs a display)
python -m tahiti_b1_retarget.viz_mujoco --mjcf "$MJCF" \
  --motion "$OUT"/amass_tahiti.pkl
```

Or the single convenience driver:
```bash
scripts/run_pipeline.sh "$SMPL" "$AMASS/SFU/0008/0008_Walking001_stageii.npz"
```

## error validation

python -m tahiti_b1_retarget.evaluate \
    --motion "$OUT/amass_raw.pkl" \
    --shape-fit "$OUT/shape_tahiti.pkl" \
    --urdf "$URDF" \
    --config "$CFG" \
    --smpl-model-dir "$SMPL" \
    --device cuda \
    --report "$OUT/eval.yaml"

---

## 8. Human-body visualizer (`human_motion_viz`)

A separate, self-contained package for previewing the *source* AMASS
clip on a human body — no robot, no retargeting. Useful for verifying
what the dataset actually contains before / outside the IK pipeline.

### 8.1 Layout

```
src/human_motion_viz/
├── package.xml, setup.py, setup.cfg, resource/human_motion_viz, README.md
├── configs/
│   └── default.yaml                  # fps, gender, model_type, viewer styling
└── human_motion_viz/
    ├── amass_loader.py               # AMASS .npz → pose tensors (+ resample)
    ├── smpl_pose.py                  # SMPL build + batched forward
    ├── cli.py                        # `python -m human_motion_viz.cli ...`
    └── viewers/
        ├── skeleton_mpl.py           # matplotlib 3D stick-figure (live or mp4)
        └── mesh_open3d.py            # interactive Open3D mesh viewer
```

`amass_loader.py` and `smpl_pose.py` are intentional duplicates of the
relevant slices of `tahiti_b1_retarget.smpl_utils` so this package has
zero import dependency on the retargeter.

### 8.2 Backends

| Backend | Deps | Use it for |
|---------|------|-----------|
| `skeleton` | matplotlib | Headless mp4/gif dumps, quick sanity checks. Always available. |
| `mesh`     | open3d     | Interactive playback of the full SMPL surface. Hotkeys: `space` pause, `.`/`,` step, `r` rewind, `s` screenshot, `q` quit. |

`--backend auto` picks `mesh` if `open3d` is importable, else `skeleton`.

### 8.3 Usage

```bash
conda activate omnih2o
export PYTHONPATH=$PWD/src/human_motion_viz:$PYTHONPATH
export SMPL=$PWD/src/data/smpl
export AMASS=$PWD/src/data/AMASS/AMASS_Complete
export OUT=$PWD/src/data/tahiti_b1

# Interactive Open3D mesh viewer
python -m human_motion_viz.cli \
  --amass "$AMASS"/SFU/0008/0008_Walking001_stageii.npz \
  --backend mesh

# Matplotlib skeleton, save mp4 (headless OK)
python -m human_motion_viz.cli \
  --amass "$AMASS"/SFU/0008/0008_Walking001_stageii.npz \
  --backend skeleton --save "$OUT"/human_viz/walk_skeleton.mp4

# Render with the shape-fit betas instead of the clip's own betas
# (apples-to-apples body shape vs. the retargeted robot)
python -m human_motion_viz.cli \
  --amass "$AMASS"/SFU/0008/0008_Walking001_stageii.npz \
  --backend mesh --betas-from "$OUT"/shape_tahiti.pkl
```

CLI flags:

| Flag | Default | Notes |
|------|---------|-------|
| `--amass` | required | AMASS stageii `.npz` path |
| `--backend` | `auto` | `auto` \| `skeleton` \| `mesh` |
| `--smpl-model-dir` | `$SMPL` | folder with `SMPL_<GENDER>.pkl` (or its parent) |
| `--gender` | clip's own | `neutral` \| `male` \| `female` |
| `--model-type` | `smpl` | `smpl` \| `smplh` \| `smplx` |
| `--num-betas` | `10` | |
| `--fps` | `30` | resamples the clip if it differs |
| `--betas-from` | none | shape pickle whose `betas` override the clip's |
| `--save` | none | (skeleton only) write mp4/gif instead of showing live |
| `--device` | `cpu` | torch device for SMPL forward |

### 8.4 Verified

- Skeleton backend renders `SFU/0008/0008_Walking001_stageii.npz`
  (806 frames @ 30 Hz) to `$OUT/human_viz/walk_skeleton.mp4` end-to-end.
- Mesh backend imports cleanly against `open3d 0.19`.
- Smoke test on new `src/data/` layout (2026-04-18): AMASS clip loads
  with expected schema (`pose_body (3225, 63)`, 120 Hz); SMPL pickles
  deserialise under `omnih2o`.

---

## 9. Results so far

Validation clip: `SFU/0008/0008_Walking001_stageii.npz`
(3225 frames @ 120 Hz → 806 frames @ 30 Hz, 26.9 s of walking).

| Metric | Value |
|--------|-------|
| Shape fit loss (keypoint MSE) | 0.0185 |
| Shape fit scale | 0.89 |
| Shape fit betas | range ±1.6 |
| Motion fit time (CPU) | 38 s |
| Final keypoint RMSE | **6.8 cm** |
| Root tilt (mean / max) | 9.5° / 19° |
| Pelvis z range | 0.79 – 0.83 m |
| Foot z range (L) | 0.02 – 0.24 m |
| Foot z range (R) | 0.02 – 0.23 m |
| Joint angle span | −1.52 … 2.05 rad (well inside limits) |

Rendered frames (from the previous `out/viz2/` run) confirm a visibly natural walking gait:
alternating leg swing, arms at side, upright torso with a mild forward
lean (consistent with human walking).

### Key design decisions that actually moved the needle

1. **List-append + `torch.stack` in FK** — inplace writes `link_pos[:, i] = …`
   killed autograd. The rewrite unblocked gradient-based IK.
2. **Beta regularizer** (`0.002·‖β‖²`) — without it, Adam drove betas
   to ±50 to explain limb-length differences. With it, betas settle in
   ±1.6 and give a realistic SMPL body.
3. **Body-frame offset quaternion** `(0.5, −0.5, −0.5, −0.5)` — SMPL's
   body axes (`+X left, +Y up, +Z fwd`) rotate into Tahiti's (`+X fwd,
   +Y left, +Z up`) via a 120° rotation about `-(1,1,1)/√3`.
   Initialising `root_quat = smpl_root_q * body_offset` places the
   robot upright on the first Adam step instead of 80° tilted.
4. **Strong root-orient anchor** (`w_root_orient = 5.0`) — without the
   anchor, IK exploits root rotation to satisfy keypoints, giving a
   26°-tilted torso. With it, tilt drops to 9.5° mean.

---

## 10. Known limitations

- **CPU throughput**: 38 s/clip means a full AMASS pass (≈14 k clips)
  is 6 days. On RTX 5080 Laptop with `--device cuda --batch-clips 8`
  the same clip drops to ~1.4 s wall (level-batched FK + multi-clip
  Adam batching), so a full pass is ~5–6 hours rather than days.
  Quality is unchanged: per-clip RMSE matches the single-clip path to
  ~0.07 mm (float-noise level).
- **Single-pose shape fit**: T-pose vs. A-pose residual is ~14 cm.
  Multi-pose fitting (averaging over several AMASS frames, as PHC
  does) would tighten this.
- **Foot contacts**: `postprocess.reduce_foot_skate` is a cheap XY
  residual trick, not a full IK re-solve with a foot-pin constraint.
  Sufficient for visualisation; RL tracking with reward gating on
  ground contact may need the stronger version.
- **Feasibility filter is minimal**: checks kp_err, root accel, limit
  saturation. Does not yet check torque plausibility or self-collision.
- **Hand-root keypoint on SMPL-H/X**: we map indices 22/23 to SMPL's
  L_Hand/R_Hand, which for SMPL-H/X refer to the first finger joints.
  Retargeting quality is unaffected at arm level but the "hand" target
  drifts a few cm from a geometric hand centre.
- **Axis mapping is configured globally**: if an AMASS subset uses a
  different world convention from stageii (older Y-up archives exist),
  the user has to tune `global_rot_rpy`.

---

## 11. Provenance

Retargeting recipe follows:

- Luo et al., **Perpetual Humanoid Control** (PHC), ICCV 2023 — canonical
  gradient-IK pipeline. <https://github.com/ZhengyiLuo/PHC>
- He et al., **OmniH2O / H2O**, CoRL 2024 / IROS 2024 — H1 adaptation
  (`grad_fit_h1_shape.py`, `grad_fit_h1.py`). <https://github.com/LeCAR-Lab/human2humanoid>
- Fu et al., **HumanPlus (HST)**, CoRL 2024.
- Xiong et al., **ASAP**, RSS 2025.
- `NVlabs/ProtoMotions`, `NVlabs/HOVER`, `YanjieZe/GMR` — adjacent
  implementations we cross-referenced for robot-agnostic IK structure.

AMASS / SMPL: <https://amass.is.tue.mpg.de/>, <https://smpl.is.tue.mpg.de/>.
