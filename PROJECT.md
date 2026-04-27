# Tahiti B1 — AMASS Motion Retargeting

A ROS 2 workspace containing:

- `tahiti_b1_description` — URDF, meshes, and launch files for the
  Tahiti B1 31-DoF humanoid.
- `tahiti_b1_retarget` — a gradient-IK pipeline that retargets AMASS
  human motion-capture clips to the Tahiti B1 skeleton (now with a
  batched GPU solver and an `evaluate` stage).
- `human_motion_viz` — standalone human-body visualizer for AMASS / SMPL
  clips. Independent of the retargeting pipeline; used to sanity-check
  what a source dataset clip looks like on a human body.
- `tahiti_b1_motion` — ROS 2 / RViz2 `motion_player` node that streams a
  retargeted clip as `/joint_states` + `world→pelvis` TF, with a launch
  file that brings up `robot_state_publisher` + RViz.
- `tahiti_b1_gui` — PyQt5 GUI that wraps the full pipeline (shape fit,
  single-clip and dataset-level retarget, MuJoCo playback, evaluation
  dashboard with per-clip pruning). Runs the CLIs as subprocesses so a
  CUDA crash can't take the GUI with it.
- `tahiti_mj_view` — minimal MuJoCo passive viewer on the compiled MJCF
  (no motion, no physics) for mesh / joint-frame inspection. Assets are
  symlinks into `tahiti_b1_retarget/assets/` and
  `tahiti_b1_description/meshes/`. `COLCON_IGNORE` keeps it out of the
  ROS build.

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
                               └────────┬──────────┘
                                        │
                           ┌────────────▼─────────────┐
                           │  evaluate.py             │
                           │  re-runs SMPL+FK to      │
                           │  score RMSE per-clip /   │
                           │  per-keypoint / per-DOF  │
                           │  → eval.yaml             │
                           └──────────────────────────┘
```

### 4.1 Shape fit (`fit_shape.py`, ~30 s CPU)

Robot in URDF zero pose → keypoint positions via `TahitiFK`.
SMPL in canonical zero pose + Y-up→Z-up rotation baked in via
`global_orient = (π/2, 0, 0)` → keypoint positions.
Adam over 10 SMPL `betas` and **three per-chain log-scales**
(`log_scale_leg`, `log_scale_arm`, `log_scale_torso`) that rescale
SMPL joint positions along the leg / arm / torso sub-trees, plus a
bone-length regulariser that drives arm scale from pose-invariant
link lengths instead of T-pose keypoint residual. Weak beta prior
(`0.002·‖β‖²`) keeps shapes inside the realistic SMPL manifold.

Writes a dict pickle with:
`{betas, scale, leg_scale, arm_scale, torso_scale, upper_scale,
gender, model_type, num_betas, target_keypoints}`. `upper_scale` is
kept for back-compat readers. Typical converged state:
`scale ≈ 0.89`, per-chain scales within ±10 %, `β ∈ ±1.6`.

### 4.2 Motion fit (`fit_motion.py`, ~40 s/clip CPU, ~1.4 s/clip GPU batched)

Per clip (or per N-clip batch with `--batch-clips N`):

1. SMPL FK with fitted betas → `(T, 22, 3)` body joint positions in
   AMASS world frame. Per-chain scales from the shape fit are applied.
2. Optional `smpl_pose_modifier` axis-angle offsets realign SMPL's
   rest pose (e.g. arm-down → arm-out) with Tahiti's URDF zero pose
   before target joints are computed.
3. Resample to 30 Hz.
4. Build keypoint targets via `joint_matches` (with optional anatomical
   local offsets) + `extend_config`.
5. Initialise `(root_pos, root_quat, q)`:
   - `root_pos` = SMPL pelvis.
   - `root_quat` = `smpl_root_q * body_frame_offset_quat`.
   - `q` = joint-limit midpoint.
6. Adam for 800 iterations minimising
   ```
   w_kp      · Σ ‖kp_robot − kp_smpl‖²   (per-keypoint weights)
 + w_vel     · Σ ‖q[t] − q[t-1]‖²
 + w_acc     · Σ ‖q[t] − 2q[t-1] + q[t-2]‖²
 + w_lim     · Σ soft_hinge(q vs [lo, hi])
 + w_root    · Σ (1 − |root_q · root_q_init|)
 + w_neutral · Σ ‖q‖²                    (bias toward URDF zero)
   ```
7. Clamp `q` to joint limits, recompute final keypoints for tracking
   rewards, serialise.

**Batched path (`--batch-clips N > 1`):** N clips are padded to the
longest length in the group and the IK loop runs once over a
`(N, T_max, *)` tensor with a frame-validity mask that zeros padding
out of every loss term. Amortises Python / CUDA launch overhead — on
the RTX 5080 Laptop, `--batch-clips 8` cuts wall time per clip ~6.5×
vs `--batch-clips 1` with no quality regression (per-clip RMSE matches
the single-clip path to ~0.07 mm, float-noise level).

Config knobs in `configs/tahiti_keypoints.yaml` under `optimizer.motion_fit`.

### 4.3 Postprocess (`postprocess.py`)

- **Ground adjust**: shift every frame so the lowest foot in the clip
  sits on `z = 0`.
- **Foot-skate reduction**: for stance frames (foot low + slow),
  subtract the XY drift of the foot so it stays planted.
- **Feasibility filter**: drop clips with final RMSE > 8 cm,
  `|root_accel| > 80 m/s²`, or joint-limit saturation on >20 % of
  frames. Writes a YAML report alongside the pickle.

### 4.4 Evaluate (`evaluate.py`)

Scores a motion pickle against a freshly-recomputed SMPL target
trajectory built from the shape-fit `betas` + per-chain scales, and
emits a YAML report. Works on both single-clip pkls and dataset-level
pkls (dict-of-clips produced by the dataset-retarget worker).

For each clip, reports:

- overall keypoint RMSE and per-frame percentiles,
- per-keypoint RMSE (one row per entry in `joint_matches`+`extend_config`),
- per-DOF stats (`std(q)`, `std(ddq)`, joint-limit saturation fraction
  with slack `--sat-eps`),
- root translation acceleration max / std,
- a sortable "worst clips" list and aggregate mean / median / p95.

`motion_pkl` (the scored pkl) is written into the report so the GUI
can infer which pkl to prune when the user drops high-RMSE clips.

### 4.5 Visualisation

- `viz_mujoco.py` — loads a lit scene wrapper around the MJCF (skybox,
  ground, lights), plays back `dof_pos` / `root_trans` / `root_rot` at
  the clip fps in MuJoCo's passive viewer. Flags: `--clip`, `--speed`,
  `--no-loop`, `--track-body` (default `pelvis`), `--z-offset`
  (default `0.06 m` to keep feet above the floor plane).
- `tahiti_b1_motion/motion_player.py` — ROS 2 node that publishes the
  same clip as `/joint_states` + `world→pelvis` TF, driven from
  `ros2 launch tahiti_b1_motion view_motion.launch.py
  motion_path:=<pkl>` (which also starts `robot_state_publisher` and
  RViz2 with the bundled config).
- `scripts/inspect_motion_jitter.py` — per-DOF jitter diagnostic that
  prints `std(q)`, `std(dq)`, `std(ddq)`, `max|dq|`, `max|ddq|` and
  joint-limit saturation sorted by `std(ddq)`; surfaces which joints
  are responsible for visible wobble.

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
│   ├── run_pipeline.sh            # shape → motion → postprocess driver
│   └── inspect_motion_jitter.py   # per-DOF jitter diagnostic
└── tahiti_b1_retarget/
    ├── __init__.py
    ├── urdf_kin.py                # URDF parser → flat kinematic chain
    ├── rotations.py               # wxyz quaternion / rpy utilities
    ├── fk_batch.py                # batched differentiable FK (PyTorch)
    ├── smpl_utils.py              # AMASS loader, SMPL build, joint names
    ├── fit_shape.py               # shape fit (Adam on betas + per-chain scales)
    ├── fit_motion.py              # single- + multi-clip batched gradient IK
    ├── evaluate.py                # SMPL-ground-truth tracking report
    ├── postprocess.py             # ground / foot / feasibility
    ├── urdf_to_mjcf.py            # URDF → standalone MJCF compiler
    └── viz_mujoco.py              # MuJoCo playback of a clip

src/tahiti_b1_gui/                 # PyQt5 dashboard (QProcess-based workers)
└── tahiti_b1_gui/
    ├── app.py                     # QMainWindow, wires the three tabs
    ├── paths.py                   # workspace layout resolver (WsPaths)
    ├── workers.py                 # ShapeFit / Retarget / DatasetRetarget / Eval
    └── tabs/
        ├── motion_tab.py          # AMASS browser + shape/retarget actions
        ├── viz_tab.py             # dataset tree → spawns viz_mujoco
        └── eval_tab.py            # single-clip + dataset metrics + prune

src/tahiti_b1_motion/              # ROS 2 RViz playback
├── launch/view_motion.launch.py
├── rviz/view_motion.rviz
└── tahiti_b1_motion/motion_player.py

src/tahiti_mj_view/                # standalone MuJoCo viewer (COLCON_IGNORE)
└── view.py
```

| File | Responsibility | Key symbols |
|------|---------------|------------|
| `urdf_kin.py` | Parse URDF → topologically sorted `(parent_idx, origin_xyz, origin_rpy, axis, joint_type, dof_index, joint_limits)`. No urdfpy/pinocchio dependency. | `UrdfChain` |
| `rotations.py` | Quaternion multiply, rotate-vec, axis-angle → quat, rpy → quat, normalize. All autograd-friendly. | `quat_mul`, `quat_rotate_vec`, `rpy_to_quat` |
| `fk_batch.py` | `nn.Module` that takes `(B, 3)`/`(B, 4)`/`(B, 31)` → `(B, L, 3)`/`(B, L, 4)` per-link pose. Uses list-append + `torch.stack` so autograd sees no inplace writes. Exposes `keypoint_positions(link_pos, link_quat, names, offsets)`. | `TahitiFK` |
| `smpl_utils.py` | AMASS loader tolerant of stageii/older formats. `build_smpl_model` auto-resolves `model_path` whether the user passes the pickle folder or its parent. `smpl_joints_from_params` pads SMPL `body_pose` from AMASS's 63 dims to 69 when the loaded model is vanilla SMPL. | `load_amass_npz`, `build_smpl_model`, `smpl_joints_from_params`, `SMPL_JOINT_NAMES` |
| `fit_shape.py` | SMPL T-pose → Tahiti T-pose with per-chain scales (`leg_scale`, `arm_scale`, `torso_scale`). Bone-length regulariser drives arm scale where keypoint residual can't. Beta reg `0.002·‖β‖²`. Writes a dict pickle (legacy readers still see `scale` as the chain mean). | `fit_shape`, CLI `main` |
| `fit_motion.py` | Single- and multi-clip batched IK. Resampling, global rotation, `smpl_pose_modifier` rest-pose alignment, body-frame offset init, masked Adam over padded `(N, T_max, *)` tensors, quat renormalisation, limit clamp, pickle serialisation. | `fit_motion`, `_solve_clip_ik`, `_solve_batch_ik`, `_global_rot_quat` |
| `evaluate.py` | Recomputes SMPL target trajectory with shape-fit scales and scores a motion pkl: per-clip / per-keypoint / per-DOF stats, worst-clip table, YAML report tagged with the source `motion_pkl`. | `evaluate`, CLI `main` |
| `postprocess.py` | Stateless numpy operations on the motion pickle. | `ground_adjust`, `reduce_foot_skate`, `feasibility_check`, `postprocess` |
| `urdf_to_mjcf.py` | Un-comments `<mujoco>`/world/float-joint blocks, strips `package://` prefixes, compiles through `mujoco.MjModel.from_xml_path`, writes the compiled MJCF via `mj_saveLastXML`, copies meshes into a sibling `meshes/` folder, rewrites `meshdir="meshes"`. | `build_mjcf`, CLI `main` |
| `viz_mujoco.py` | Wraps the robot MJCF with a lit scene (skybox, ground, lights, tracking camera on `--track-body`), streams one retargeted clip to `mujoco.viewer.launch_passive`. `--z-offset` (default 0.06 m) keeps feet above the plane. | `play`, `_build_scene_model`, CLI `main` |
| `inspect_motion_jitter.py` | Parses the URDF's moving joints, prints per-DOF `std(q)` / `std(dq)` / `std(ddq)` / `max|·|` / limit-saturation, plus root translational-acceleration and quaternion-sign-flip stats. | CLI entry point |
| `tahiti_b1_gui/workers.py` | `_PipelineWorker` base runs each CLI stage as its own `QProcess` (tqdm `N/M` is parsed into `progress`). `ShapeFitWorker` / `RetargetWorker` / `DatasetRetargetWorker` / `EvalWorker` chain the stages for the three tabs. `DatasetRetargetWorker` resumes from existing dataset pkl, merges new clips in-process, maintains a `<name>.dropped.yaml` skip manifest. | `_PipelineWorker`, `DatasetRetargetWorker` |
| `tahiti_b1_gui/paths.py` | Climbs from CWD to find the ROS 2 workspace, exposes URDF / config / SMPL / AMASS / MJCF / output paths and per-dataset naming helpers (`dataset_pkl`, `dataset_new_pkl`, `dataset_eval_yaml`, …). | `WsPaths` |
| `tahiti_b1_motion/motion_player.py` | ROS 2 node: loads a motion pkl, publishes `/joint_states` in URDF-document order + `world → pelvis` TF at the clip's native fps × `rate_scale`. Enforces quaternion hemisphere continuity. | `MotionPlayer` |
| `tahiti_mj_view/view.py` | Pure MuJoCo passive viewer (no physics, no motion). | `view`, CLI `main` |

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

# Primary keypoint pairs. Each entry is
#   [smpl_joint, tahiti_link, weight]                      or
#   [smpl_joint, tahiti_link, weight, [ox, oy, oz]]
# The optional 4th element is a local offset in the link's frame, used
# when a URDF link origin doesn't coincide with the SMPL joint's
# anatomical centre (torso_link, hip pitch links, knees …). Shoulders
# are upweighted to 2.0 to cap error propagation into elbow/wrist/hand.
joint_matches:
  - [Pelvis,     pelvis,                    1.0]
  - [L_Hip,      left_hip_pitch_link,       1.0, [0.0, -0.035,  0.025]]
  - [R_Hip,      right_hip_pitch_link,      1.0, [0.0,  0.035,  0.025]]
  - [L_Knee,     left_knee_link,            1.0, [0.0, -0.055,  0.0]]
  - [R_Knee,     right_knee_link,           1.0, [0.0,  0.055,  0.0]]
  - [Spine1,     waist_yaw_link,            0.5, [0.0, 0.0, 0.07]]
  - [Spine3,     torso_link,                0.5, [0.0925, 0.0, 0.25]]
  - [L_Shoulder, left_shoulder_pitch_link,  2.0]
  - [R_Shoulder, right_shoulder_pitch_link, 2.0]
  - ...

# Virtual keypoints extended off an existing link.
extend_config:
  - {name: head,       parent_link: neck_pitch_link,          local_offset: [0,0,0.12],     smpl_match: Head,   weight: 1.0}
  - {name: left_toe,   parent_link: left_ankle_pitch_link,    local_offset: [0.12,0,-0.04], smpl_match: L_Foot, weight: 0.5}
  - {name: right_toe,  parent_link: right_ankle_pitch_link,   local_offset: [0.12,0,-0.04], smpl_match: R_Foot, weight: 0.5}
  - {name: left_hand,  parent_link: left_wrist_yaw_link,      local_offset: [0.08,0,0],     smpl_match: L_Hand, weight: 0.3}
  - {name: right_hand, parent_link: right_wrist_yaw_link,     local_offset: [0.08,0,0],     smpl_match: R_Hand, weight: 0.3}

# Axis-angle offsets applied to SMPL's rest pose before FK so that
# SMPL's A/T-pose aligns with Tahiti's URDF zero pose.
smpl_pose_modifier:
  L_Shoulder: [0.0, 0.0,  1.5707963]   # arm-down -> arm-out alignment
  R_Shoulder: [0.0, 0.0, -1.5707963]
  L_Elbow:    [0.0, 0.0,  0.0]
  R_Elbow:    [0.0, 0.0,  0.0]
  L_Hip:      [0.0, 0.0,  0.0]
  R_Hip:      [0.0, 0.0,  0.0]

optimizer:
  shape_fit:  { iters: 2000, lr: 0.05 }
  motion_fit:
    iters: 800
    lr: 0.03
    w_keypoint:    1.0
    w_smooth_vel:  0.05
    w_smooth_accel: 0.01
    w_joint_limit: 10.0
    w_root_orient: 5.0    # pull toward smpl_root_q * body_offset
    w_neutral:     0.02   # bias DOFs toward zero (avoid bent-knee crouch)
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

### 7.1 One-time setup (any machine)

The workspace ships with `environment.yml` (GPU-only conda env named
`omnih2o_gpu`) and `scripts/bootstrap.sh`. The bootstrap script:

1. creates / updates the `omnih2o_gpu` conda env from `environment.yml`,
2. `pip install -e`s `tahiti_b1_retarget`, `tahiti_b1_gui`,
   `human_motion_viz` so they're importable from anywhere (no
   `PYTHONPATH` exports),
3. compiles the MJCF if missing,
4. runs `colcon build` for the ROS 2 packages.

```bash
git clone <repo> b1_ros2_ws && cd b1_ros2_ws
# place SMPL pickles in src/data/smpl/ and AMASS clips in src/data/AMASS/
bash scripts/bootstrap.sh
```

After it finishes, every shell session just needs:

```bash
conda activate omnih2o_gpu
source install/setup.bash       # only required for ROS 2 / RViz playback
```

### 7.2 Commands

All CLIs auto-detect the workspace root by walking up from the current
directory (or `$TAHITI_WS` if set), so paths like `--urdf`, `--config`,
`--smpl-model-dir`, `--mjcf`, `--out`, `--shape-fit` default to the
workspace-relative locations and only need to be passed when overriding.

```bash
# 1. shape fit  → writes src/data/tahiti_b1/shape_tahiti.pkl
tahiti-fit-shape --gender neutral

# 2. motion fit  (--batch-clips defaults to 8 for GPU)
tahiti-fit-motion src/data/AMASS/AMASS_Complete/SFU/0008/0008_Walking001_stageii.npz

# 3. postprocess
tahiti-postprocess

# 4. evaluate (tracking-quality report)
tahiti-evaluate

# 5. visualize (MuJoCo passive viewer; needs a display)
tahiti-viz
#   extra flags: --clip NAME  --speed 1.5  --no-loop
#                --track-body pelvis  --z-offset 0.06

# 6. (optional) per-DOF jitter diagnostic
python src/tahiti_b1_retarget/scripts/inspect_motion_jitter.py \
  src/data/tahiti_b1/amass_tahiti.pkl \
  src/tahiti_b1_description/urdf/tahiti_b1.urdf --top 10

# (optional) rebuild MJCF
tahiti-build-mjcf
```

To run on a different machine: clone the repo, drop `src/data/` in
place, run `bash scripts/bootstrap.sh`, and the same commands work.

### 7.3 ROS 2 / RViz playback (`tahiti_b1_motion`)

```bash
source install/setup.bash
ros2 launch tahiti_b1_motion view_motion.launch.py \
  motion_path:=src/data/tahiti_b1/amass_tahiti.pkl \
  clip:=''                \
  rate_scale:=1.0         \
  loop:=true
```

Starts `robot_state_publisher`, the `motion_player` node (publishes
`/joint_states` + `world→pelvis` TF), and RViz2 with the bundled
`view_motion.rviz` config.

### 7.4 PyQt5 GUI (`tahiti_b1_gui`)

```bash
conda activate omnih2o_gpu
tahiti-gui --device cuda
```

Three tabs, backed by QProcess workers in `tahiti_b1_gui.workers`:

- **Motion Selection** — AMASS browser rooted at `src/data/AMASS/`.
  Pick a single `.npz` to retarget one clip, or a folder to batch-retarget
  every `.npz` under it into one dataset pkl at
  `$OUT/<folder>/<folder>.pkl`. Resume mode skips clips already present
  in the dataset pkl *and* clips listed in the sibling
  `<name>.dropped.yaml` skip manifest (written whenever the feasibility
  filter drops a clip or `fit_motion` can't load one).
- **Visualization** — tree view over `$OUT`. Dataset folders expand
  lazily to their clip keys; selecting a clip spawns
  `tahiti_b1_retarget.viz_mujoco` in its own process so a renderer
  crash never takes down the GUI.
- **Evaluation** — loads a `*.eval.yaml`. Single-clip yamls show the
  per-keypoint breakdown. Dataset yamls add a sortable per-clip table
  with mean / median / p95 RMSE, multi-select **Remove from dataset**,
  and a threshold slider that previews how many clips would be dropped
  and commits by rewriting the pkl + re-running `evaluate`.

### 7.5 Inspect the robot alone (`tahiti_mj_view`)

```bash
conda activate omnih2o_gpu
python src/tahiti_mj_view/view.py              # default MJCF
python src/tahiti_mj_view/view.py --mjcf path/to/other.xml
```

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
conda activate omnih2o_gpu

CLIP=src/data/AMASS/AMASS_Complete/SFU/0008/0008_Walking001_stageii.npz

# Interactive Open3D mesh viewer
human-motion-viz --amass "$CLIP" --backend mesh

# Matplotlib skeleton, save mp4 (headless OK)
human-motion-viz --amass "$CLIP" --backend skeleton \
  --save src/data/tahiti_b1/human_viz/walk_skeleton.mp4

# Render with the shape-fit betas instead of the clip's own betas
human-motion-viz --amass "$CLIP" --backend mesh \
  --betas-from src/data/tahiti_b1/shape_tahiti.pkl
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
5. **Per-chain shape scales + bone-length regulariser** (`leg_scale`,
   `arm_scale`, `torso_scale`). A single scalar scale averaged the
   errors; the keypoint loss alone then collapses `arm_scale` to ~0.55
   because AMASS arm-down keypoints contradict Tahiti's arm-out zero
   pose. Driving arm scale from pose-invariant bone lengths instead
   keeps all three chains near 1.0 and cuts upper-body RMSE.
6. **Anatomical local offsets in `joint_matches`** — URDF link origins
   rarely coincide with SMPL's anatomical joint centres (`torso_link`
   sits 30 cm below Spine3; hip pitch links are lateral of the SMPL
   hip). Supplying `[ox, oy, oz]` offsets per keypoint removes the
   saturation the waist joints used to hit trying to close that gap.
7. **Batched multi-clip Adam with frame-mask** — padding N clips to
   `T_max` and masking padding out of every loss term gives a ~6.5×
   GPU speedup with no quality cost (matches single-clip to ~0.07 mm).

---

## 10. Known limitations

- **CPU throughput**: 38 s/clip means a full AMASS pass (≈14 k clips)
  is 6 days. On RTX 5080 Laptop with `--device cuda --batch-clips 8`
  the same clip drops to ~1.4 s wall (level-batched FK + multi-clip
  Adam batching), so a full pass is ~5–6 hours rather than days.
  Quality is unchanged: per-clip RMSE matches the single-clip path to
  ~0.07 mm (float-noise level). The GUI's resume + `dropped.yaml` skip
  manifest make the full pass safely interruptible.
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
