#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Default to whatever `python` is active (e.g. an activated conda env with
# TensorFlow 2.x). Override with PYTHON_BIN for a specific interpreter.
PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
  cat <<'EOF'
Usage:
  ./run.sh reproduce [options...]
  ./run.sh smoke
  ./run.sh convert

Commands:
  reproduce  Evaluate all fold checkpoints (prefers the quantized .tflite models).
  smoke      Evaluate one file from fold 0 as a quick load test.
  convert    Re-create models/*.tflite from the original models/*.hdf5 checkpoints.
             Needs tf_keras; runs with TF_USE_LEGACY_KERAS=1.

Environment:
  PYTHON_BIN  Python with TensorFlow 2.x. Default: python (use the active env).
EOF
}

command="${1:-reproduce}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$command" in
  reproduce)
    "$PYTHON_BIN" "$ROOT_DIR/code/reproduce_esc50.py" \
      --base-dir "$ROOT_DIR" \
      --data-folder EF_ESC50 \
      --dataset-dir data/audio/ESC50 \
      --model-dir models \
      "$@"
    ;;
  smoke)
    "$PYTHON_BIN" "$ROOT_DIR/code/reproduce_esc50.py" \
      --base-dir "$ROOT_DIR" \
      --data-folder EF_ESC50 \
      --dataset-dir data/audio/ESC50 \
      --model-dir models \
      --folds 0 \
      --limit 1 \
      --workers 1
    ;;
  convert)
    TF_USE_LEGACY_KERAS=1 "$PYTHON_BIN" "$ROOT_DIR/code/convert_to_tflite.py" \
      --model-dir models \
      --out-dir models \
      "$@"
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: $command" >&2
    usage >&2
    exit 2
    ;;
esac
