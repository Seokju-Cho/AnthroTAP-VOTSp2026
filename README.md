# AnthroTAP trackers on VOTSp2026 Point Tracking

Self-contained, reproducible integration of **[AnthroTAP](https://github.com/cvlab-kaist/AnthroTAP)**
point trackers — **TAPNext** and **LocoTrack** — with the
**[VOTSp2026 Point Tracking Challenge](https://www.votchallenge.net/vots2026/)**
via the [VOT toolkit](https://github.com/votchallenge/toolkit)'s `folderpython`
protocol.

This repo provides thin tracker *wrappers* that adapt the AnthroTAP models to the
VOT folder protocol, plus scripts to run the trackers on the benchmark, visualize
predictions vs ground truth, and package a submission.

## Repository layout

```
.
├── trackers/
│   ├── tapnext_tracker.py      # TAPNext wrapper (online, 256x256)
│   └── locotrack_tracker.py    # LocoTrack wrapper (offline, LOCO_MODEL_H/W)
├── viz/
│   ├── visualize.py            # overlay one tracker vs GT  -> viz_out/
│   └── visualize_compare.py    # two trackers side-by-side  -> viz_compare_out/
├── scripts/
│   ├── setup.sh                # deps + AnthroTAP + checkpoints + dataset
│   ├── run_eval.sh             # run a tracker (vot evaluate) -> predictions
│   └── pack.sh                 # vot pack + manifest sanitization
├── trackers.ini                # VOT tracker registry (relative paths)
├── requirements.txt
└── README.md
```

`AnthroTAP/`, `workspace/`, checkpoints, visualization outputs (`viz_out/`,
`viz_compare_out/`), and `*.zip` are git-ignored (fetched/produced by the scripts).

## Requirements

- A **CUDA GPU** (the wrappers require it; TAPNext builds its blocks on CUDA).
- Python 3.11, and the packages in `requirements.txt` (notably `torch`,
  `torchvision`, `vot-toolkit`, `mediapy`, `opencv-python`, `einops`). Install a
  torch build matching your CUDA.

## Pre-trained weights

From the AnthroTAP authors:

| Model | Pre-trained Weights |
|-------|---------------------|
| Anthro-LocoTrack-B | [Link](https://drive.google.com/file/d/1Rj7sIby_ylZkuy4pccAA28dtqvJQUH-A) |
| Anthro-TAPNext | [Link](https://drive.google.com/drive/folders/1OdzorMk1mk1hfRzllejAZ5c8qRn89VRa) |

`scripts/setup.sh` downloads these into `AnthroTAP/` as `Anthro-LocoTrack.ckpt`
and `Anthro-TAPNext.ckpt`. You can also download them manually and place them
there.

## Usage

```bash
# 1. Set up everything (installs deps, clones AnthroTAP, downloads the
#    LocoTrack checkpoint + the vots2026/point dataset, inits the workspace).
bash scripts/setup.sh
#    For TAPNext, also place Anthro-TAPNext.ckpt at AnthroTAP/Anthro-TAPNext.ckpt
#    (obtain it from the AnthroTAP authors).

# 2. Run a tracker on the benchmark (produces predictions). Needs a GPU.
bash scripts/run_eval.sh AnthroLocoTrack       # LocoTrack 384x512
bash scripts/run_eval.sh TAPNext               # TAPNext 256

# 3. Visualize (GPU-free; reads stored predictions).
python viz/visualize.py                                   # TAPNext overlays -> viz_out/
VOTSP_TRACKER=AnthroLocoTrack python viz/visualize.py     # LocoTrack overlays
python viz/visualize_compare.py                           # TAPNext | LocoTrack -> viz_compare_out/

# 4. Package a submission (sanitizes the manifest; does NOT upload).
bash scripts/pack.sh AnthroLocoTrack          # -> submission_AnthroLocoTrack.zip
```

Visualization legend: **ring = GT**, **filled dot = prediction**, **line =
per-frame error**; an ✕ marks GT-occluded frames; color distinguishes points.

## Dataset & ground truth

`vot initialize vots2026/point` downloads, from the official server
`https://data.votchallenge.net/vots2026/point/`, both the color frames **and**
the per-sequence *annotations* (which contain `groundtruth_ptN.txt` +
`groundtruth_ptN_visible.value`). So the ground truth ships with the public
dataset — the visualization scripts read it to overlay GT.

To submit (not done by this repo): register a tracker short name, then upload the
zip from `scripts/pack.sh` to the [evaluation server](https://eu.aihub.ml/competitions/263).
The submission's `manifest.yml` `identifier` must match the registered name.

## Credits

- **AnthroTAP: Learning Point Tracking with Real-World Motion** (Kim, Cho et al.,
  CVPR 2026) — the fine-tuned TAPNext / LocoTrack models.
- **LocoTrack** (Cho et al., ECCV 2024) and the TAP-Net / TAPIR / TAPNext line of
  work — the base architectures.
- **VOTSp2026** benchmark, inspired by **AllTracker** (Harley et al., ICCV 2025),
  and the **VOT toolkit**.
