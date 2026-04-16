# MJCF Assets

`tahiti_b1.xml` is a MuJoCo MJCF compiled from the description URDF.
It is not checked in — build it once with:

```bash
python -m tahiti_b1_retarget.urdf_to_mjcf \
  --urdf  src/tahiti_b1_description/urdf/tahiti_b1.urdf \
  --meshes src/tahiti_b1_description/meshes \
  --out   src/tahiti_b1_retarget/assets/tahiti_b1.xml
```

The builder un-comments the `<mujoco>` and floating-base blocks in
the URDF, strips `package://` prefixes from mesh paths, compiles
through MuJoCo, and writes a standalone MJCF with a sibling
`meshes/` directory.
