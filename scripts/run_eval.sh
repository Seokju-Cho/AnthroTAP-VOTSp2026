#!/usr/bin/env bash
# Run one tracker on vots2026/point to produce tracking predictions.
# Requires a CUDA GPU on the current machine. No cluster/scheduler needed.
#
#   bash scripts/run_eval.sh TAPNext
#   bash scripts/run_eval.sh AnthroLocoTrack        # LocoTrack @ 384x512
#
# Predictions are written under workspace/results/<TRACKER>/. Package them for
# submission with scripts/pack.sh.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
TRACKER="${1:-AnthroLocoTrack}"
WS="$REPO/workspace"

export PYTHONUNBUFFERED=1

echo "[run] tracker=$TRACKER workspace=$WS"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU required'; print('[run] GPU:', torch.cuda.get_device_name(0))"

vot evaluate --workspace "$WS" "$TRACKER"

echo "[run] done. predictions in $WS/results/$TRACKER/"
