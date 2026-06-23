"""Side-by-side comparison of TWO trackers vs ground truth, in one video.

For each sequence, builds a single video with two panels (sharing frames and GT):
    LEFT  = tracker A    (ring=GT, dot=pred, line=error)
    RIGHT = tracker B
so the two models can be compared frame-by-frame.

Reads each tracker's stored predictions via vot.region.io.read_trajectory. GPU-free.

Config via env:
  VOTSP_WORKSPACE   workspace dir (default: ./workspace)
  VOTSP_TRACKER_A   left tracker id  (default: TAPNext)
  VOTSP_TRACKER_B   right tracker id (default: AnthroLocoTrack)
  VOTSP_LABEL_A / VOTSP_LABEL_B   panel titles (default: tracker ids)
  VOTSP_VIZ_OUT     output dir (default: ./viz_compare)

Usage:
    python visualize_compare.py [seq1 seq2 ...]
"""

import os
import sys
import glob

import numpy as np
import cv2
import mediapy as media

from vot.region.io import read_trajectory
from vot.region import Point

WS = os.path.abspath(os.environ.get("VOTSP_WORKSPACE", "workspace"))
OUT_DIR = os.path.abspath(os.environ.get("VOTSP_VIZ_OUT", "viz_compare_out"))
SEQ_DIR = os.path.join(WS, "sequences")

TRACKERS = [
    (os.environ.get("VOTSP_TRACKER_A", "TAPNext"), os.environ.get("VOTSP_LABEL_A", os.environ.get("VOTSP_TRACKER_A", "TAPNext"))),
    (os.environ.get("VOTSP_TRACKER_B", "AnthroLocoTrack"), os.environ.get("VOTSP_LABEL_B", os.environ.get("VOTSP_TRACKER_B", "AnthroLocoTrack"))),
]

PALETTE = [
    (255, 64, 64), (64, 200, 64), (64, 128, 255), (255, 200, 0), (220, 64, 220),
    (0, 220, 220), (255, 128, 0), (160, 96, 255), (96, 255, 160), (255, 96, 160),
]


def seq_fps(seq):
    try:
        for ln in open(os.path.join(SEQ_DIR, seq, "sequence")):
            if ln.startswith("fps="):
                return max(1, int(float(ln.strip().split("=", 1)[1])))
    except Exception:
        pass
    return 20


def list_points(seq):
    gts = sorted(glob.glob(os.path.join(SEQ_DIR, seq, "groundtruth_pt*.txt")))
    return [int(os.path.basename(g)[len("groundtruth_pt"):-len(".txt")]) for g in gts]


def read_gt(seq, pt, T):
    gt, vis = [None] * T, [True] * T
    lines = [l.strip() for l in open(os.path.join(SEQ_DIR, seq, f"groundtruth_pt{pt}.txt"))]
    for i in range(min(T, len(lines))):
        s = lines[i]
        if s and s != "0" and "," in s:
            try:
                x, y = s.split(",")[:2]
                gt[i] = (float(x), float(y))
            except ValueError:
                pass
    vpath = os.path.join(SEQ_DIR, seq, f"groundtruth_pt{pt}_visible.value")
    if os.path.isfile(vpath):
        vlines = [l.strip() for l in open(vpath)]
        for i in range(min(T, len(vlines))):
            try:
                vis[i] = float(vlines[i]) > 0.5
            except ValueError:
                pass
    return gt, vis


def read_pred(tracker, seq, pt, T):
    pred = [None] * T
    base = os.path.join(WS, "results", tracker, "baseline", seq, f"{seq}_pt{pt}_001")
    path = base + ".bin" if os.path.isfile(base + ".bin") else base + ".txt"
    if not os.path.isfile(path):
        return pred
    regions = read_trajectory(path)
    for i in range(min(T, len(regions))):
        if isinstance(regions[i], Point):
            pred[i] = (float(regions[i].x), float(regions[i].y))
    return pred


def draw_panel(base_img, title, pts, gts, preds, trail, i):
    img = base_img.copy()
    W = img.shape[1]
    for j, p in enumerate(pts):
        color = PALETTE[j % len(PALETTE)]
        gt, vis = gts[p]
        pr = preds[p][i]
        g = gt[i]
        if pr is not None:
            px, py = int(round(pr[0])), int(round(pr[1]))
            trail[p].append((px, py)); trail[p] = trail[p][-12:]
            for k in range(1, len(trail[p])):
                cv2.line(img, trail[p][k - 1], trail[p][k], color, 1, cv2.LINE_AA)
            cv2.circle(img, (px, py), 4, color, -1, cv2.LINE_AA)
        if g is not None:
            gx, gy = int(round(g[0])), int(round(g[1]))
            cv2.circle(img, (gx, gy), 7, color, 2 if vis[i] else 1, cv2.LINE_AA)
            if not vis[i]:
                cv2.drawMarker(img, (gx, gy), color, cv2.MARKER_TILTED_CROSS, 10, 1, cv2.LINE_AA)
            if pr is not None:
                cv2.line(img, (gx, gy), (int(round(pr[0])), int(round(pr[1]))), color, 1, cv2.LINE_AA)
    bar = np.zeros((34, W, 3), dtype=np.uint8)
    cv2.putText(bar, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return np.concatenate([bar, img], axis=0)


def visualize_sequence(seq):
    frame_paths = sorted(glob.glob(os.path.join(SEQ_DIR, seq, "color", "*.jpg")) +
                         glob.glob(os.path.join(SEQ_DIR, seq, "color", "*.png")))
    if not frame_paths:
        print(f"[cmp] {seq}: no frames"); return None
    T = len(frame_paths)
    pts = list_points(seq)
    gts = {p: read_gt(seq, p, T) for p in pts}

    preds_by_tracker = {}
    for tid, _ in TRACKERS:
        pr = {p: read_pred(tid, seq, p, T) for p in pts}
        if not any(any(v is not None for v in pr[p]) for p in pts):
            print(f"[cmp] {seq}: no results for {tid}, skipping sequence"); return None
        preds_by_tracker[tid] = pr

    trails = {tid: {p: [] for p in pts} for tid, _ in TRACKERS}
    out = []
    for i, fp in enumerate(frame_paths):
        base = cv2.cvtColor(cv2.imread(fp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        panels = [draw_panel(base, title, pts, gts, preds_by_tracker[tid], trails[tid], i)
                  for tid, title in TRACKERS]
        combined = np.concatenate(panels, axis=1)
        cv2.putText(combined, f"{seq}  f{i+1}/{T}  (ring=GT dot=pred line=err)",
                    (8, combined.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        out.append(combined)

    os.makedirs(OUT_DIR, exist_ok=True)
    video = np.stack(out, axis=0)
    mp4 = os.path.join(OUT_DIR, f"{seq}_compare.mp4")
    media.write_video(mp4, video, fps=seq_fps(seq))
    idxs = np.linspace(0, T - 1, min(4, T)).astype(int)
    montage = np.concatenate([video[k] for k in idxs], axis=0)
    media.write_image(os.path.join(OUT_DIR, f"{seq}_compare_montage.png"), montage)
    print(f"[cmp] {seq}: T={T} pts={len(pts)} -> {mp4}")
    return mp4


DEFAULT_SEQS = [
    "animaltrack_deer_5", "crohd_HT21-03",
    "dexycb_20200709-subject-01__20200709_141754_v00",
    "badja_horsejump-low", "egopoints_P04_04_start_28868_end_29108",
]


def main():
    seqs = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_SEQS
    made = []
    for seq in seqs:
        if not os.path.isdir(os.path.join(SEQ_DIR, seq)):
            print(f"[cmp] {seq}: not found"); continue
        try:
            r = visualize_sequence(seq)
            if r:
                made.append(r)
        except Exception as e:
            print(f"[cmp] {seq}: ERROR {type(e).__name__}: {e}")
    print(f"[cmp] done. {len(made)} comparison video(s) in {OUT_DIR}")


if __name__ == "__main__":
    main()
