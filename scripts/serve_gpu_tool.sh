#!/usr/bin/env bash
# Start one foreground loopback service. Nothing here controls the robot or other services.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
gpu="${DFC_GPU_ROOT:-$HOME/dfc-gpu}"
perception="${DFC_PERCEPTION_ROOT:-$HOME/dfc-perception}"
export PYTHONPATH="$repo/src:$gpu/cuTAMP"
tool="${1:-}"
case "$tool" in
  sam3)
    python="$perception/venv/bin/python"
    port=28191
    options=(--checkpoint "$perception/weights/sam3/sam3.pt")
    ;;
  foundationstereo)
    python="$perception/venv/bin/python"
    port=28192
    options=(--checkpoint "$perception/weights/foundationstereo/model.pth"
             --repo "$perception/repos/FoundationStereo" --warmup 720x1280)
    ;;
  molmo)
    export CUDA_VISIBLE_DEVICES=""
    python="$gpu/molmo-env/bin/python"
    port=28194
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
    options=(--checkpoint "$gpu/Molmo2-4B-bf16" --device cpu)
    ;;
  curobo|cutamp)
    python="$gpu/venv/bin/python"
    export CUDA_HOME="$gpu/cuda"
    export PATH="$gpu/venv/bin:$CUDA_HOME/bin:$PATH"
    port=28195
    if [[ "$tool" == cutamp ]]; then port=28196; fi
    options=(--robot-model "${DFC_GPU_ROBOT_MODEL:-$gpu/open.json}")
    ;;
  *) echo "Usage: $0 sam3|foundationstereo|molmo|curobo|cutamp [dfc-tool-server options]" >&2; exit 2 ;;
esac
shift
exec "$python" -m dual_flexiv_control.tools.server --tool "$tool" --port "$port" "${options[@]}" "$@"
