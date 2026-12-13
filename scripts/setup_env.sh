#!/usr/bin/env bash
set -euo pipefail

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$SKILL_DIR/.venv"

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/pip" install --upgrade pip
"$VENV_DIR/bin/pip" install opencv-python-headless mediapipe numpy scipy "git+https://github.com/cvg/GeoCalib.git"

MODEL_PATH="$SKILL_DIR/assets/pose_landmarker_full.task"
if [ ! -f "$MODEL_PATH" ]; then
  mkdir -p "$SKILL_DIR/assets"
  curl -fL -o "$MODEL_PATH" "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
fi
echo "Venv & pose model ready at: $SKILL_DIR"
