#!/usr/bin/env bash
# One-shot setup: install deps, fetch AnthroTAP model code + checkpoints, and
# initialize the VOT workspace (downloads the vots2026/point dataset).
#
#   bash scripts/setup.sh
#
# Run from anywhere; paths are resolved relative to this repo. Requires internet
# and (for evaluation later) a CUDA GPU. No cluster/scheduler needed.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

echo "[setup] repo: $REPO"

# 1) Python dependencies (skip with SKIP_PIP=1 if you manage the env yourself).
if [[ "${SKIP_PIP:-0}" != "1" ]]; then
  echo "[setup] installing Python dependencies ..."
  python -m pip install -r requirements.txt
fi

# 2) AnthroTAP model code.
if [[ ! -d AnthroTAP/locotrack_pytorch ]]; then
  echo "[setup] cloning AnthroTAP ..."
  git clone https://github.com/cvlab-kaist/AnthroTAP.git AnthroTAP
else
  echo "[setup] AnthroTAP already present, skipping clone."
fi

# 3) Checkpoints from the AnthroTAP authors (placed under AnthroTAP/).
#    Anthro-LocoTrack-B:  https://drive.google.com/file/d/1Rj7sIby_ylZkuy4pccAA28dtqvJQUH-A
#    Anthro-TAPNext:      https://drive.google.com/drive/folders/1OdzorMk1mk1hfRzllejAZ5c8qRn89VRa
if [[ ! -f AnthroTAP/Anthro-LocoTrack.ckpt ]]; then
  echo "[setup] downloading Anthro-LocoTrack.ckpt ..."
  python -m gdown 1Rj7sIby_ylZkuy4pccAA28dtqvJQUH-A -O AnthroTAP/Anthro-LocoTrack.ckpt
else
  echo "[setup] Anthro-LocoTrack.ckpt already present."
fi
if [[ ! -f AnthroTAP/Anthro-TAPNext.ckpt ]]; then
  echo "[setup] downloading Anthro-TAPNext checkpoint (Drive folder) ..."
  python -m gdown --folder \
    https://drive.google.com/drive/folders/1OdzorMk1mk1hfRzllejAZ5c8qRn89VRa \
    -O AnthroTAP/_tapnext_dl || true
  found="$(find AnthroTAP/_tapnext_dl -name '*.ckpt' 2>/dev/null | head -1 || true)"
  if [[ -n "$found" ]]; then
    mv "$found" AnthroTAP/Anthro-TAPNext.ckpt
    rm -rf AnthroTAP/_tapnext_dl
    echo "[setup] -> AnthroTAP/Anthro-TAPNext.ckpt"
  else
    echo "[setup] NOTE: could not auto-locate a .ckpt in the TAPNext folder."
    echo "        Download it manually (see the weights table in README) to:"
    echo "        $REPO/AnthroTAP/Anthro-TAPNext.ckpt   (only needed for the TAPNext tracker)"
  fi
else
  echo "[setup] Anthro-TAPNext.ckpt already present."
fi

# 4) VOT workspace + dataset (vots2026/point). Ground truth ships with the
#    dataset, so local analysis works.
if [[ ! -d workspace/sequences ]]; then
  echo "[setup] initializing VOT workspace (downloads vots2026/point dataset ~2.6GB) ..."
  vot initialize vots2026/point --workspace ./workspace
else
  echo "[setup] workspace already initialized, skipping dataset download."
fi

# 5) Register our trackers in the workspace.
cp trackers.ini workspace/trackers.ini
echo "[setup] copied trackers.ini -> workspace/trackers.ini"

echo "[setup] done. Next: bash scripts/run_eval.sh AnthroLocoTrack"
