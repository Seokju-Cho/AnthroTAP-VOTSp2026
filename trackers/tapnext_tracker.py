"""AnthroTAP TAPNext wrapper for the VOT folder protocol (VOTSp2026 point tracking).

The VOT `folderpython` protocol runs this module as `python -m tapnext_tracker`
with the current working directory set to a temporary folder that contains, for
one sequence:

  * frames_color.txt      -- absolute paths to the video frames, one per line
  * query_<oid>.txt       -- one file per tracked point:
        line 1: query frame offset (integer; frames are 0-indexed)
        line 2: query location as a VOT region (a Point "x,y") in ORIGINAL pixels

This tracks every queried point with the AnthroTAP-fine-tuned TAPNext model and
writes, for each query, output_<oid>.txt with EXACTLY one line per frame:
"0" before the query offset, then "x,y" (original image pixels) from the offset
onward. (The VOT folder runtime rejects the run if a file's line count != number
of frames.)

Faithful reproduction of the AnthroTAP evaluation pipeline:
  * frames resized to 256x256 with mediapy.resize_video (square; aspect not kept)
  * video normalized to [-1, 1] via (uint8/255)*2 - 1   (NOT ImageNet mean/std)
  * query_points fed as (t, y, x) in 256px; output tracks are (x, y) in 256px
  * causal online forward (frame-by-frame recurrent state); no reverse pass
  * float32 (no autocast)

Configuration via environment variables:
  ANTHROTAP_DIR        path to the AnthroTAP repo (default: <repo>/AnthroTAP)
  ANTHRO_TAPNEXT_CKPT  path to Anthro-TAPNext.ckpt (default: $ANTHROTAP_DIR/Anthro-TAPNext.ckpt)
"""

import os
import sys

# Resolve the AnthroTAP model code so `from models.tapnext import TAPNext` works.
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
ANTHROTAP_DIR = os.environ.get("ANTHROTAP_DIR", os.path.join(_REPO, "AnthroTAP"))
_LOCO = os.path.join(ANTHROTAP_DIR, "locotrack_pytorch")
if os.path.isdir(_LOCO) and _LOCO not in sys.path:
    sys.path.insert(0, _LOCO)

import numpy as np
import cv2
import torch
import mediapy as media

from vot.region.io import parse_region
from vot.region import Point

from models.tapnext import TAPNext

# TAPNext uses a fixed 256x256 input (32x32 patches = size of its learned image
# position embedding); it cannot take other sizes without interpolating it.
MODEL_RES = 256

CKPT_PATH = os.environ.get(
    "ANTHRO_TAPNEXT_CKPT", os.path.join(ANTHROTAP_DIR, "Anthro-TAPNext.ckpt")
)


def load_model():
    """Load AnthroTAP-fine-tuned TAPNext from its Lightning checkpoint.

    The checkpoint's state_dict keys are prefixed with 'model.' (the LocoTrackModel
    wrapper); we strip that and load into a bare TAPNext. TAPNext builds its
    recurrent blocks on CUDA, so a GPU is required.
    """
    if not os.path.isfile(CKPT_PATH):
        raise FileNotFoundError(f"TAPNext checkpoint not found: {CKPT_PATH}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for TAPNext but torch.cuda.is_available() is False")

    print(f"[tapnext] loading checkpoint: {CKPT_PATH}", flush=True)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state_dict = {(k[len("model."):] if k.startswith("model.") else k): v
                  for k, v in state_dict.items()}

    model = TAPNext(image_size=(MODEL_RES, MODEL_RES))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"State dict mismatch loading TAPNext. "
            f"missing={list(missing)[:8]} unexpected={list(unexpected)[:8]}"
        )
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print("[tapnext] model loaded.", flush=True)
    return model


def read_frames(frame_paths):
    """Read frames as a (T, H0, W0, 3) uint8 RGB array (original resolution)."""
    imgs = []
    for p in frame_paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read frame: {p}")
        imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return np.stack(imgs, axis=0)


def preprocess(frames_uint8):
    """Resize to 256x256 (mediapy) and normalize to [-1, 1]; (T, 256, 256, 3)."""
    resized = media.resize_video(frames_uint8, (MODEL_RES, MODEL_RES))  # uint8
    video = resized.astype(np.float32) / 255.0 * 2.0 - 1.0
    return torch.from_numpy(np.ascontiguousarray(video))


@torch.no_grad()
def track(model, video_cpu, queries_tyx):
    """Causal online forward tracking.

    video_cpu: (T, 256, 256, 3) float32 CPU tensor in [-1, 1].
    queries_tyx: (Q, 3) (t, y, x) in 256px (t = absolute query frame index).
    Returns: (Q, T, 2) numpy of (x, y) in 256px.
    """
    T = video_cpu.shape[0]
    device = next(model.parameters()).device
    qp = queries_tyx.to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, Q, 3)

    tracks_per_frame = []
    frame = video_cpu[0:1].unsqueeze(0).to(device)  # (1, 1, 256, 256, 3)
    out = model(frame, qp)
    state = out["tracking_state"]
    tracks_per_frame.append(out["tracks"])  # (1, Q, 1, 2)
    for k in range(1, T):
        frame = video_cpu[k:k + 1].unsqueeze(0).to(device)
        out = model(frame, state=state)
        state = out["tracking_state"]
        tracks_per_frame.append(out["tracks"])
    tracks = torch.cat(tracks_per_frame, dim=2)  # (1, Q, T, 2) = (x, y)
    return tracks[0].float().cpu().numpy()


def main():
    frame_files = sorted(f for f in os.listdir(".") if f.startswith("frames_") and f.endswith(".txt"))
    assert frame_files, "No frames_*.txt found in current directory"
    frames_file = "frames_color.txt" if "frames_color.txt" in frame_files else frame_files[0]
    with open(frames_file) as fp:
        frame_paths = [ln.strip() for ln in fp if ln.strip()]
    T = len(frame_paths)
    assert T > 0, "frames file is empty"

    query_files = sorted(f for f in os.listdir(".") if f.startswith("query_") and f.endswith(".txt"))
    assert query_files, "No query_*.txt found in current directory"

    queries = []  # (oid, offset, qx0, qy0) in ORIGINAL pixels
    for qf in query_files:
        oid = qf[len("query_"):-len(".txt")]
        with open(qf) as fp:
            lines = [ln.strip() for ln in fp if ln.strip()]
        offset = int(round(float(lines[0])))
        state = parse_region(lines[1])
        qx0, qy0 = (float(state.x), float(state.y)) if isinstance(state, Point) else (None, None)
        queries.append((oid, offset, qx0, qy0))

    frames_uint8 = read_frames(frame_paths)
    H0, W0 = frames_uint8.shape[1], frames_uint8.shape[2]
    print(f"[tapnext] frames={T} orig_size={W0}x{H0} queries={len(queries)}", flush=True)
    video_cpu = preprocess(frames_uint8)

    sx = MODEL_RES / float(W0)
    sy = MODEL_RES / float(H0)
    q_rows = []
    for oid, offset, qx0, qy0 in queries:
        cx, cy = (W0 / 2.0, H0 / 2.0) if qx0 is None else (qx0, qy0)
        # Clamp to the valid pixel-CENTER range [0.5, 255.5]: grid_sample (used to
        # look up the query positional embedding, align_corners=False) zero-pads at
        # exactly 0/256, which would corrupt an exact-border query.
        qx_m = min(max(cx * sx, 0.5), float(MODEL_RES) - 0.5)
        qy_m = min(max(cy * sy, 0.5), float(MODEL_RES) - 0.5)
        t = min(max(offset, 0), T - 1)
        q_rows.append([float(t), qy_m, qx_m])  # (t, y, x)
    queries_tyx = torch.tensor(q_rows, dtype=torch.float32)

    model = load_model()
    print(f"[tapnext] tracking {len(queries)} point(s) over {T} frames...", flush=True)
    tracks_xy = track(model, video_cpu, queries_tyx)  # (Q, T, 2) in 256px (x, y)

    inv_sx = W0 / float(MODEL_RES)
    inv_sy = H0 / float(MODEL_RES)
    for i, (oid, offset, _qx0, _qy0) in enumerate(queries):
        off = min(max(offset, 0), T)
        with open(f"output_{oid}.txt", "w") as fp:
            for t in range(T):
                if t < off:
                    fp.write("0\n")
                else:
                    px = float(tracks_xy[i, t, 0]) * inv_sx
                    py = float(tracks_xy[i, t, 1]) * inv_sy
                    fp.write(f"{px},{py}\n")
    print(f"[tapnext] done. wrote {len(queries)} output file(s), {T} lines each.", flush=True)


if __name__ == "__main__":
    main()
