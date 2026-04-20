#!/usr/bin/env bash
# End-to-end AMASS -> Tahiti B1 retargeting.
#
# Usage: scripts/run_pipeline.sh <smpl_model_dir> <amass_glob> [out_dir]
#   smpl_model_dir : folder with SMPLH_NEUTRAL.pkl etc.
#   amass_glob     : shell glob pointing at AMASS .npz files
#   out_dir        : default <repo>/src/data/tahiti_b1
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"

SMPL_DIR=${1:?"smpl_model_dir required"}
AMASS_GLOB=${2:?"amass glob required"}
OUT=${3:-${REPO_ROOT}/src/data/tahiti_b1}
URDF="${REPO_ROOT}/src/tahiti_b1_description/urdf/tahiti_b1.urdf"
MESHES="${REPO_ROOT}/src/tahiti_b1_description/meshes"
CFG="${REPO_ROOT}/src/tahiti_b1_retarget/configs/tahiti_keypoints.yaml"
MJCF="${REPO_ROOT}/src/tahiti_b1_retarget/assets/tahiti_b1.xml"

mkdir -p "${OUT}"

if [ ! -f "${MJCF}" ]; then
  echo "[build] MJCF missing -- compiling from URDF"
  python -m tahiti_b1_retarget.urdf_to_mjcf --urdf "${URDF}" --meshes "${MESHES}" --out "${MJCF}"
fi

echo "[1/3] shape fit"
python -m tahiti_b1_retarget.fit_shape \
  --urdf "${URDF}" --config "${CFG}" \
  --smpl-model-dir "${SMPL_DIR}" --gender neutral \
  --out "${OUT}/shape_tahiti.pkl"

echo "[2/3] motion fit"
# shellcheck disable=SC2086  # intentional word-split for glob
python -m tahiti_b1_retarget.fit_motion \
  --urdf "${URDF}" --config "${CFG}" \
  --shape-fit "${OUT}/shape_tahiti.pkl" \
  --smpl-model-dir "${SMPL_DIR}" \
  --out "${OUT}/amass_raw.pkl" \
  ${AMASS_GLOB}

echo "[3/3] postprocess"
python -m tahiti_b1_retarget.postprocess \
  --in "${OUT}/amass_raw.pkl" --out "${OUT}/amass_tahiti.pkl" \
  --config "${CFG}" --urdf "${URDF}"

echo "done -> ${OUT}/amass_tahiti.pkl"
