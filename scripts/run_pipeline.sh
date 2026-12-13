#!/usr/bin/env bash
set -euo pipefail

# One-click Video-to-White-Model pipeline runner
# Usage:
#   bash scripts/run_pipeline.sh <video.mp4> <female|male> <out.blend> [num_poses]

if [ "$#" -lt 3 ]; then
  echo "Usage: bash scripts/run_pipeline.sh <video.mp4> <female|male> <out.blend> [num_poses]" >&2
  exit 1
fi

VIDEO_PATH="$1"
GENDER="$2"
OUT_BLEND="$3"
NUM_POSES="${4:-1}"

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="$SKILL_DIR/.venv/bin/python"
BLENDER_BIN="${BLENDER_BIN:-/Applications/Blender.app/Contents/MacOS/Blender}"

if [ ! -x "$PY_BIN" ]; then
  echo "[1/5] Setting up isolated Python .venv..."
  bash "$SKILL_DIR/scripts/setup_env.sh"
fi

OUT_DIR="$(dirname "$OUT_BLEND")"
OUT_BASE="$(basename "$OUT_BLEND" .blend)"
POSE_JSON="$OUT_DIR/${OUT_BASE}_pose.json"
ARM_NAME="女_红_骨架"
if [ "$GENDER" = "male" ]; then
  ARM_NAME="男_蓝_骨架"
fi

echo "[2/5] Extracting exact shot cuts + 2D/3D pose (num_poses=$NUM_POSES)..."
"$PY_BIN" "$SKILL_DIR/scripts/extract_pose.py" "$VIDEO_PATH" "$POSE_JSON" --num-poses "$NUM_POSES"

echo "[3/5] Running GeoCalib camera focal length + ground-plane calibration..."
"$PY_BIN" "$SKILL_DIR/scripts/calibrate_camera_ground.py" "$VIDEO_PATH" "$POSE_JSON"

echo "[4/5] Initializing Blender white-model scene with ground plane, reference grid & standard IK/FK rig..."
"$BLENDER_BIN" --background --python "$SKILL_DIR/scripts/init_white_model_scene.py" -- "$VIDEO_PATH" "$POSE_JSON" "$GENDER" "$OUT_BLEND"

echo "[5/5] Solving 1:1 full-body matchmove IK + One-Euro anti-jitter + zero-drift foot-contact lock..."
"$BLENDER_BIN" --background "$OUT_BLEND" --python "$SKILL_DIR/scripts/apply_matchmove_ik.py" -- "$POSE_JSON" "$ARM_NAME" "$OUT_BLEND" --person 0

echo "Done! Open in Blender: $OUT_BLEND"
