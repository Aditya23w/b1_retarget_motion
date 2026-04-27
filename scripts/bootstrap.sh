#!/usr/bin/env bash
# One-shot bootstrap for the Tahiti B1 retargeting workspace.
#
# Creates (or updates) the GPU conda env, installs the three Python
# packages editable, compiles the MJCF, and builds the ROS 2 packages.
# Run this once on a fresh machine. Re-running is safe.
#
# Usage:  bash scripts/bootstrap.sh
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="omnih2o_gpu"
ENV_FILE="${WS}/environment.yml"

echo "[bootstrap] workspace: ${WS}"

# ---------------------------------------------------------------- conda env
if ! command -v conda >/dev/null 2>&1; then
  echo "[bootstrap] ERROR: conda not on PATH. Install miniconda/anaconda first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[bootstrap] updating existing env ${ENV_NAME}"
  conda env update -n "${ENV_NAME}" -f "${ENV_FILE}" --prune
else
  echo "[bootstrap] creating env ${ENV_NAME}"
  conda env create -f "${ENV_FILE}"
fi

conda activate "${ENV_NAME}"

# ---------------------------------------------------------------- pip pkgs
echo "[bootstrap] pip install -e for the three Python packages"
pip install -e "${WS}/src/tahiti_b1_retarget" \
            -e "${WS}/src/tahiti_b1_gui" \
            -e "${WS}/src/human_motion_viz"

# ---------------------------------------------------------------- MJCF
MJCF="${WS}/src/tahiti_b1_retarget/assets/tahiti_b1.xml"
if [ ! -f "${MJCF}" ]; then
  echo "[bootstrap] building MJCF"
  TAHITI_WS="${WS}" tahiti-build-mjcf
else
  echo "[bootstrap] MJCF already present, skipping"
fi

# ---------------------------------------------------------------- ROS 2
if command -v colcon >/dev/null 2>&1; then
  echo "[bootstrap] colcon build (ROS packages only)"
  ( cd "${WS}" && colcon build \
      --packages-select tahiti_b1_description tahiti_b1_motion )
else
  echo "[bootstrap] colcon not found, skipping ROS build"
fi

cat <<EOF

[bootstrap] done.

To use the workspace in a new shell:
  conda activate ${ENV_NAME}
  source ${WS}/install/setup.bash    # only if you ran colcon
  export TAHITI_WS=${WS}             # optional; auto-detected from CWD too

Then any of:
  tahiti-fit-shape
  tahiti-fit-motion <path/to/clip.npz>
  tahiti-postprocess
  tahiti-evaluate
  tahiti-viz
  tahiti-gui
  human-motion-viz --amass <path/to/clip.npz>
EOF
