"""AnthroTAP LocoTrack wrapper for the VOT folder protocol (VOTSp2026 point tracking).

Same folder-protocol contract as tapnext_tracker.py (reads frames_color.txt +
query_<oid>.txt from cwd, writes output_<oid>.txt with exactly one line per frame:
"0" before the query offset, "x,y" in ORIGINAL image pixels after).

Wraps the AnthroTAP-fine-tuned LocoTrack (TAPIR-family) model. Differences from
the TAPNext wrapper:
  * model: LocoTrack(model_size='base', num_pips_iter=4); Anthro-LocoTrack.ckpt
  * resolution: frames resized to LOCO_MODEL_H x LOCO_MODEL_W (default 384x512),
    refinement done at the same resolution
  * inference: OFFLINE — the whole clip is processed at once (not recurrent)

Shared with the AnthroTAP eval pipeline: [-1, 1] normalization (NOT ImageNet),
mediapy resize, (t, y, x) queries, (x, y) output tracks, float32.

Configuration via environment variables:
  ANTHROTAP_DIR          path to the AnthroTAP repo (default: <repo>/AnthroTAP)
  ANTHRO_LOCOTRACK_CKPT  path to Anthro-LocoTrack.ckpt (default: $ANTHROTAP_DIR/Anthro-LocoTrack.ckpt)
  LOCO_MODEL_H / LOCO_MODEL_W   input resolution (default 384 / 512)
"""

import os
import sys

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

from models.locotrack_model import LocoTrack

# LocoTrack is fully convolutional / attention based, so any size works.
MODEL_H = int(os.environ.get("LOCO_MODEL_H", "384"))
MODEL_W = int(os.environ.get("LOCO_MODEL_W", "512"))

CKPT_PATH = os.environ.get(
    "ANTHRO_LOCOTRACK_CKPT", os.path.join(ANTHROTAP_DIR, "Anthro-LocoTrack.ckpt")
)

# Cost-volume query chunking (memory only; does not affect results).
QUERY_CHUNK = 64


def load_model():
    if not os.path.isfile(CKPT_PATH):
        raise FileNotFoundError(f"LocoTrack checkpoint not found: {CKPT_PATH}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for LocoTrack but torch.cuda.is_available() is False")

    print(f"[locotrack] loading checkpoint: {CKPT_PATH}", flush=True)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state_dict = {(k[len("model."):] if k.startswith("model.") else k): v
                  for k, v in state_dict.items()}
    model = LocoTrack(model_size="base", num_pips_iter=4)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"State dict mismatch loading LocoTrack. "
            f"missing={list(missing)[:8]} unexpected={list(unexpected)[:8]}"
        )
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print("[locotrack] model loaded.", flush=True)
    return model


def read_frames(frame_paths):
    imgs = []
    for p in frame_paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read frame: {p}")
        imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return np.stack(imgs, axis=0)


def preprocess(frames_uint8):
    resized = media.resize_video(frames_uint8, (MODEL_H, MODEL_W))  # uint8 (T,H,W,3)
    video = resized.astype(np.float32) / 255.0 * 2.0 - 1.0
    return torch.from_numpy(np.ascontiguousarray(video))


@torch.no_grad()
def track(model, video_cpu, queries_tyx):
    """Offline LocoTrack forward over the whole clip.

    Returns (Q, T, 2) numpy of (x, y) in model pixels. Retries with a smaller
    query chunk on CUDA OOM.
    """
    device = next(model.parameters()).device
    video = video_cpu.unsqueeze(0).to(device)          # (1, T, H, W, 3)
    qp = queries_tyx.to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, Q, 3)

    chunk = QUERY_CHUNK
    while True:
        try:
            out = model(video, qp, query_chunk_size=chunk,
                        refinement_resolutions=[(MODEL_H, MODEL_W)])
            return out["tracks"][0].float().cpu().numpy()  # (Q, T, 2) = (x, y)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chunk <= 1:
                raise
            chunk = max(1, chunk // 2)
            print(f"[locotrack] CUDA OOM -> retrying with query_chunk_size={chunk}", flush=True)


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

    queries = []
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
    print(f"[locotrack] frames={T} orig_size={W0}x{H0} model={MODEL_W}x{MODEL_H} queries={len(queries)}", flush=True)
    video_cpu = preprocess(frames_uint8)

    sx = MODEL_W / float(W0)
    sy = MODEL_H / float(H0)
    q_rows = []
    for oid, offset, qx0, qy0 in queries:
        cx, cy = (W0 / 2.0, H0 / 2.0) if qx0 is None else (qx0, qy0)
        qx_m = min(max(cx * sx, 0.5), float(MODEL_W) - 0.5)
        qy_m = min(max(cy * sy, 0.5), float(MODEL_H) - 0.5)
        t = min(max(offset, 0), T - 1)
        q_rows.append([float(t), qy_m, qx_m])  # (t, y, x)
    queries_tyx = torch.tensor(q_rows, dtype=torch.float32)

    model = load_model()
    print(f"[locotrack] tracking {len(queries)} point(s) over {T} frames (offline)...", flush=True)
    tracks_xy = track(model, video_cpu, queries_tyx)  # (Q, T, 2) (x, y) in model pixels

    inv_sx = W0 / float(MODEL_W)
    inv_sy = H0 / float(MODEL_H)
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
    print(f"[locotrack] done. wrote {len(queries)} output file(s), {T} lines each.", flush=True)


if __name__ == "__main__":
    main()
