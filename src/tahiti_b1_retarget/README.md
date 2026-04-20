# tahiti_b1_retarget

AMASS → Tahiti B1 motion retargeting. Adapts the PHC / OmniH2O
gradient-IK recipe to the Tahiti B1's 31-DoF kinematics.

## Pipeline overview

```
AMASS .npz ──► SMPL-H FK (with fitted betas) ──► keypoint targets
                                                      │
                                                      ▼
                                   Adam IK over (root_pose, q[31])
                                                      │
                                                      ▼
                                 postprocess (ground, foot skate, filter)
                                                      │
                                                      ▼
                                         tahiti_amass.pkl
```

## One-time setup

1. Install deps: `pip install torch smplx numpy pyyaml tqdm mujoco`.
2. Download SMPL-H body model (`SMPLH_{MALE,FEMALE,NEUTRAL}.pkl`) from
   <https://mano.is.tue.mpg.de/> and place in e.g. `~/smpl_models/smplh/`.
3. Register at <https://amass.is.tue.mpg.de/> and download at least one
   AMASS sub-dataset (e.g. `CMU`).
4. Build the MuJoCo MJCF once:

   ```bash
   python -m tahiti_b1_retarget.urdf_to_mjcf \
     --urdf   src/tahiti_b1_description/urdf/tahiti_b1.urdf \
     --meshes src/tahiti_b1_description/meshes \
     --out    src/tahiti_b1_retarget/assets/tahiti_b1.xml
   ```

## End-to-end run

```bash
export URDF=src/tahiti_b1_description/urdf/tahiti_b1.urdf
export CFG=src/tahiti_b1_retarget/configs/tahiti_keypoints.yaml
export SMPL=$PWD/src/data/smpl
export OUT=$PWD/src/data/tahiti_b1

# 1. Shape fit (one-off, ~1 min CPU)
python -m tahiti_b1_retarget.fit_shape \
  --urdf $URDF --config $CFG --smpl-model-dir $SMPL \
  --gender neutral --out $OUT/shape_tahiti.pkl

# 2. Motion fit (one clip or many)
python -m tahiti_b1_retarget.fit_motion \
  --urdf $URDF --config $CFG \
  --shape-fit $OUT/shape_tahiti.pkl \
  --smpl-model-dir $SMPL \
  --out $OUT/amass_raw.pkl --device cpu \
  path/to/amass/CMU/01_01_poses.npz path/to/amass/CMU/01_02_poses.npz

# 3. Postprocess (ground, foot skate, feasibility)
python -m tahiti_b1_retarget.postprocess \
  --in $OUT/amass_raw.pkl --out $OUT/amass_tahiti.pkl \
  --config $CFG --urdf $URDF

# 4. Visual sanity check
python -m tahiti_b1_retarget.viz_mujoco \
  --mjcf src/tahiti_b1_retarget/assets/tahiti_b1.xml \
  --motion $OUT/amass_tahiti.pkl
```

## Key tuning knobs

- `configs/tahiti_keypoints.yaml`:
  - `smpl_pose_modifier` -- if shoulders look rotated 90° off in the
    MuJoCo viewer, add/flip these entries first.
  - `global_rot_axis_angle` -- if the pelvis lands on the floor or lies
    sideways, your Y-up → Z-up rotation is wrong.
  - `optimizer.motion_fit.iters` / `lr` -- raise for higher fidelity,
    lower for speed.
- `joint_matches` weights -- raise ankle/wrist weights if the end
  effectors track poorly; lower the spine weights if the torso fights
  the legs.

## Output pickle format

```python
{
  clip_name: {
    'dof_pos':     (T, 31) float32,   # joint angles in URDF actuated order
    'root_trans':  (T, 3)  float32,
    'root_rot':    (T, 4)  float32,   # wxyz
    'keypoint_pos':(T, K, 3) float32, # after IK, for RL tracking rewards
    'fps':         30.0,
    'source':      '.../CMU/01_01_poses.npz',
    'final_kp_err': float,
  },
  ...
}
```

Drop-in for ExBody / OmniH2O / ASAP tracking controllers.
