"""Convert the Tahiti B1 URDF to a standalone MuJoCo MJCF.

The description URDF has both the `<mujoco>` compiler block and the
`world`/`floating_base_joint` declarations commented out. MuJoCo needs
both: a compiler meshdir hint, and a free joint on the root body so
the robot can float in the world. This utility un-comments those
blocks in a temporary URDF, hands it to MuJoCo for parsing, and writes
a compiled MJCF (with mesh asset table) next to this module.

Usage:
    python -m tahiti_b1_retarget.urdf_to_mjcf \
        --urdf src/tahiti_b1_description/urdf/tahiti_b1.urdf \
        --meshes src/tahiti_b1_description/meshes \
        --out src/tahiti_b1_retarget/assets/tahiti_b1.xml
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
from pathlib import Path


URDF_MUJOCO_BLOCK = (
    '<mujoco>\n'
    '  <compiler meshdir="meshes" discardvisual="false" />\n'
    '</mujoco>\n\n'
    '<link name="world" />\n'
    '<joint name="floating_base_joint" type="floating">\n'
    '  <parent link="world" />\n'
    '  <child link="pelvis" />\n'
    '</joint>'
)


def _uncomment_mujoco_blocks(urdf_text: str) -> str:
    """Replace the commented-out MuJoCo+world+floating-base block with an active one."""
    # The raw URDF wraps both blocks in a single HTML comment. Detect by leading token.
    pattern = re.compile(r'<!--\s*<mujoco>.*?</joint>\s*-->', flags=re.DOTALL)
    if not pattern.search(urdf_text):
        # Already active, nothing to do.
        return urdf_text
    return pattern.sub(URDF_MUJOCO_BLOCK, urdf_text)


def build_mjcf(urdf_path: Path, mesh_dir: Path, out_path: Path) -> Path:
    import mujoco  # imported lazily so package install doesn't require mujoco

    urdf_path = urdf_path.resolve()
    mesh_dir = mesh_dir.resolve()
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = urdf_path.read_text()
    patched = _uncomment_mujoco_blocks(raw)
    # Strip `package://tahiti_b1_description/meshes/` so the mesh loader uses meshdir.
    patched = patched.replace('package://tahiti_b1_description/meshes/', '')

    # Copy meshes next to the MJCF so MuJoCo can find them later.
    out_mesh_dir = out_path.parent / 'meshes'
    out_mesh_dir.mkdir(parents=True, exist_ok=True)
    for stl in mesh_dir.glob('*.STL'):
        target = out_mesh_dir / stl.name
        if not target.exists():
            shutil.copy2(stl, target)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # MuJoCo resolves relative meshdir from the URDF file's directory.
        (tmp / 'meshes').symlink_to(mesh_dir, target_is_directory=True)
        tmp_urdf = tmp / 'tahiti_b1.urdf'
        tmp_urdf.write_text(patched)

        model = mujoco.MjModel.from_xml_path(str(tmp_urdf))
        # mj_saveLastXML writes the XML last parsed, referencing the original
        # mesh paths. We save it to our out_path and rewrite the meshdir
        # attribute so it resolves relative to the final output location.
        mujoco.mj_saveLastXML(str(out_path), model)

    xml_str = out_path.read_text()
    xml_str = re.sub(r'meshdir="[^"]*"', 'meshdir="meshes"', xml_str)
    out_path.write_text(xml_str)
    return out_path


def main() -> None:
    from .paths import WsPaths
    ws = WsPaths.try_discover()
    ap = argparse.ArgumentParser()
    ap.add_argument('--urdf', type=Path, default=ws.urdf if ws else None)
    ap.add_argument('--meshes', type=Path, default=ws.meshes if ws else None)
    ap.add_argument('--out', type=Path, default=ws.mjcf if ws else None)
    args = ap.parse_args()
    for k in ('urdf', 'meshes', 'out'):
        if getattr(args, k) is None:
            ap.error(f'--{k} is required (workspace not auto-detected)')

    out = build_mjcf(args.urdf, args.meshes, args.out)
    print(f'Wrote MJCF: {out}')


if __name__ == '__main__':
    main()
